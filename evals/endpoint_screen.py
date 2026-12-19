"""CPU endpointing screen: Silero VAD artifacts and thresholds scored on end-of-speech delay and spurious ends.

    python -m evals.endpoint_screen --arm base=silero-vad-onnx:0.3 --arm v63=silero-vad-onnx-6.3:0.3 \
        --limit-sermons 26 --out $D/endpoint_screen_1

An arm is ``name=<models.lock key or .onnx path>:<threshold>``. Each arm runs the live ONNX runtime
(``tools.vad_runtime.NumpyOnnxVAD``, 512-sample frames at 16 kHz) over every dev-split sermon, then the live
end rule of ``dry_run_ab.py``: an utterance ends on the frame where ``int(0.5 * 16000 / 512)`` = 15 silent
frames in a row have been seen, if the buffer holds at least 0.7 s. A shorter buffer is dropped with no event.
The VAD runs in the same frame loop and its state is reset where the live loop resets it (see ``LIVE_FIDELITY``);
the 8 s force cut (smart and hard) is modelled, the music hold is not. Ground truth is the Deepgram word times. A reference pause is a gap of at
least ``--min-silence`` between two words. Delay = first end event inside the gap minus the end of the earlier
word. A delay below the silence window minus one frame is an early end (the VAD heard silence before the
reference word end): counted in ``early_end``, kept out of ``delay`` and kept in ``delay_all``. Missed = no event before the next word starts. Spurious = an event inside a word or inside a shorter gap.
Extra = another event in a long gap, or one outside the first-to-last word span (counted apart, not spurious).
Dev sermons only: the test split is refused. The report and the JSONL are never overwritten.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from evals import stats

FRAME = 512
SR = 16000
MIN_SILENCE_S = 0.5  # settings.vad.silence_trigger default
MIN_BUFFER_S = 0.7  # dry_run_ab.py: shortest buffer that may end an utterance
REGISTRY = Path(__file__).parent / "registry" / "sermon_splits.json"
MAX_UTTERANCE_S = 8.0  # settings.vad.max_utterance default; live force cut
MIN_CUT_SAMPLES = 8000  # _compute_force_cut: smart cut needs a boundary beyond 0.5 s
EARLY_TOL_S = FRAME / SR  # one frame of slack on the silence window
METRICS = ("delay_mean", "missed_rate", "spurious_per_min", "extra_per_min", "early_end_rate")
LIVE_FIDELITY = {
    "modelled_reset_sites": ["start", "silence_end", "short_silence_discard", "hard_force_cut"],
    "omitted_reset_sites": ["music_hold_resume", "operator_pause", "capture_error", "early_clause_cut"],
    "omitted_reason": "music hold needs the music classifier; the others are not part of a replayed sermon",
}


def end_events(vad, audio, threshold: float, silence_s: float = MIN_SILENCE_S) -> tuple[list[float], dict]:
    """Run the VAD and the live end rule of dry_run_ab.py in one frame loop.

    Returns (end-event times in s, counts). The VAD state is reset where the live loop resets it: at the start,
    after a silence end, after a short-silence discard (buffer < 0.7 s) and after a hard force cut. A smart force
    cut (split at the last silence boundary) keeps the VAD state, like live. Force-cut events are returned too.
    """
    max_silence = int(silence_s * SR / FRAME)
    n = {"resets": 0, "force_cuts": 0, "short_discards": 0}

    def reset():
        vad.reset_states()
        n["resets"] += 1

    reset()
    buffered = silence = boundary = 0
    out = []
    for i in range(0, len(audio) - FRAME + 1, FRAME):
        k = i // FRAME
        if float(vad(audio[i : i + FRAME], SR).item()) > threshold:
            buffered += 1
            silence = 0
        else:
            if buffered and silence == 0:
                boundary = buffered
            silence += 1
            if buffered and silence < max_silence:
                buffered += 1
        if not buffered:
            continue
        dur = buffered * FRAME / SR
        if dur < MIN_BUFFER_S and silence >= max_silence:
            buffered = silence = boundary = 0
            n["short_discards"] += 1
            reset()
        elif silence >= max_silence:
            out.append((k + 1) * FRAME / SR)
            buffered = silence = boundary = 0
            reset()
        elif dur >= MAX_UTTERANCE_S:
            out.append((k + 1) * FRAME / SR)
            n["force_cuts"] += 1
            if boundary * FRAME > MIN_CUT_SAMPLES:  # smart cut: keep the tail after the last silence boundary
                buffered -= boundary
            else:  # hard cut
                buffered = silence = 0
                reset()
            boundary = 0
    return out, n


def score(
    words: list[tuple[float, float]],
    events: list[float],
    min_silence: float = MIN_SILENCE_S,
    silence_s: float = MIN_SILENCE_S,
) -> dict:
    """Delay, missed, spurious and extra counts of one sermon. ``words`` are (start, end), sorted."""
    window = int(silence_s * SR / FRAME) * FRAME / SR
    pauses = [
        (words[i][1], words[i + 1][0]) for i in range(len(words) - 1) if words[i + 1][0] - words[i][1] >= min_silence
    ]
    delays, used, missed = [], set(), 0
    for lo, hi in pauses:
        hit = next((n for n, t in enumerate(events) if lo <= t < hi), None)
        if hit is None:
            missed += 1
        else:
            delays.append(events[hit] - lo)
            used.add(hit)
    first, last = words[0][0], words[-1][1]
    spurious = extra = 0
    for n, t in enumerate(events):
        if n in used:
            continue
        if t < first or t >= last or any(lo <= t < hi for lo, hi in pauses):
            extra += 1
        else:
            spurious += 1
    return {
        "delays": [d for d in delays if d >= window - EARLY_TOL_S],
        "delays_all": delays,
        "early_end": sum(d < window - EARLY_TOL_S for d in delays),
        "pauses": len(pauses),
        "missed": missed,
        "spurious": spurious,
        "extra": extra,
        "minutes": (last - first) / 60,
    }


def aggregate(rows: list[dict]) -> dict:
    delays = [d for r in rows for d in r["delays"]]
    delays_all = [d for r in rows for d in r["delays_all"]]
    hits = len(delays_all)
    pauses, minutes = sum(r["pauses"] for r in rows), sum(r["minutes"] for r in rows)
    return {
        "sermons": len(rows),
        "pauses": pauses,
        "missed": sum(r["missed"] for r in rows),
        "missed_rate": sum(r["missed"] for r in rows) / pauses if pauses else 0.0,
        "spurious": sum(r["spurious"] for r in rows),
        "extra": sum(r["extra"] for r in rows),
        "spurious_per_min": sum(r["spurious"] for r in rows) / minutes if minutes else 0.0,
        "extra_per_min": sum(r["extra"] for r in rows) / minutes if minutes else 0.0,
        "early_end": sum(r["early_end"] for r in rows),
        "early_end_rate": sum(r["early_end"] for r in rows) / hits if hits else 0.0,
        "delay_all_p50": float(np.percentile(delays_all, 50)) if delays_all else None,
        "delay_all_p95": float(np.percentile(delays_all, 95)) if delays_all else None,
        "delay_p50": float(np.percentile(delays, 50)) if delays else None,
        "delay_p95": float(np.percentile(delays, 95)) if delays else None,
    }


def per_sermon_values(row: dict) -> dict:
    return {
        "delay_mean": float(np.mean(row["delays"])) if row["delays"] else None,
        "missed_rate": row["missed"] / row["pauses"] if row["pauses"] else None,
        "spurious_per_min": row["spurious"] / row["minutes"] if row["minutes"] else None,
        "extra_per_min": row["extra"] / row["minutes"] if row["minutes"] else None,
        "early_end_rate": row["early_end"] / len(row["delays_all"]) if row["delays_all"] else None,
    }


def compare(a: dict, b: dict, resamples: int = 2000) -> dict:
    """Paired bootstrap by sermon of mean(b - a) for each metric. ``a``, ``b``: {sermon: per_sermon_values}."""
    out = {"n_sermons": len(a.keys() & b.keys())}
    for m in METRICS:
        ids = [s for s in sorted(a.keys() & b.keys()) if a[s][m] is not None and b[s][m] is not None]
        out[m] = (
            stats.paired_bootstrap([b[s][m] for s in ids], [a[s][m] for s in ids], resamples, 0).as_dict()
            if ids
            else None
        )
    return out


def select_sermons(registry: dict, ids: list[str] | None, limit: int | None) -> list[str]:
    split = {s["id"]: s["split"] for s in registry["sermons"]}
    if ids:
        bad = [i for i in ids if split.get(i) != "dev"]
        if bad:
            raise SystemExit(f"refused: not dev split: {bad}")
        chosen = list(ids)
    else:
        chosen = sorted(i for i, s in split.items() if s == "dev")
    return chosen[:limit] if limit else chosen


def parse_arm(text: str) -> tuple[str, str, float]:
    try:
        name, rest = text.split("=", 1)
        key, thr = rest.rsplit(":", 1)
        return name, key, float(thr)
    except ValueError:
        raise SystemExit(f"bad --arm {text!r}: want name=<lock key or .onnx path>:<threshold>") from None


def check_out(out: Path) -> None:
    for name in ("report.json", "sermons.jsonl"):
        if (out / name).exists():
            raise SystemExit(f"refused: {out / name} exists")


def resolve_artifact(key: str) -> tuple[str, str]:
    """(path, sha256). A lock key is checked against models.lock.json; a bare path is only hashed."""
    import hashlib

    from engines.model_paths import load_model_manifest, resolve_model_path

    path = resolve_model_path(key, local_only=True)
    if path is None or not Path(path).is_file():
        raise SystemExit(f"artifact not found: {key}")
    sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    want = load_model_manifest()["models"].get(key, {}).get("sha256")
    if want and want != sha:
        raise SystemExit(f"sha256 mismatch for {key}")
    return path, sha


def load_sermon(vid: str) -> tuple[list[tuple[float, float]], str]:
    from evals.fill_src_asr import find_transcript

    tp = find_transcript(vid)
    if tp is None:
        raise FileNotFoundError(f"no Deepgram transcript for {vid}")
    dg = json.loads(tp.read_text())
    return [(w["start"], w["end"]) for w in dg["words"]], dg["audio_path"]


def read_audio_16k(path: str) -> np.ndarray:
    import soundfile as sf

    data, sr = sf.read(path, dtype="float32", always_2d=True)
    data = data.mean(axis=1)
    if sr != SR:
        n = round(len(data) * SR / sr)
        data = np.interp(np.linspace(0, len(data) - 1, n), np.arange(len(data)), data).astype(np.float32)
    return data


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arm", action="append", required=True, help="name=<lock key or .onnx path>:<threshold>")
    ap.add_argument("--sermons", help="comma-separated dev sermon ids (default: all dev)")
    ap.add_argument("--limit-sermons", type=int)
    ap.add_argument("--min-silence", type=float, default=MIN_SILENCE_S)
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    arms = [parse_arm(t) for t in a.arm]
    if len({n for n, _, _ in arms}) != len(arms):
        raise SystemExit("arm names must be unique")
    out = Path(a.out)
    check_out(out)
    ids = select_sermons(json.loads(REGISTRY.read_text()), a.sermons.split(",") if a.sermons else None, a.limit_sermons)
    from tools.vad_runtime import NumpyOnnxVAD

    meta = {n: resolve_artifact(k) for n, k, _ in arms}
    vads = {n: NumpyOnnxVAD(meta[n][0]) for n, _, _ in arms}
    out.mkdir(parents=True, exist_ok=True)
    rows: dict[str, dict[str, dict]] = {n: {} for n, _, _ in arms}
    with (out / "sermons.jsonl").open("w") as fh:
        for vid in ids:
            words, audio_path = load_sermon(vid)
            audio = read_audio_16k(audio_path)
            for n, _, thr in arms:
                events, counts = end_events(vads[n], audio, thr, a.min_silence)
                r = score(words, events, a.min_silence, a.min_silence)
                rows[n][vid] = r
                fh.write(
                    json.dumps({"arm": n, "sermon": vid, "threshold": thr, "events": len(events), **counts, **r}) + "\n"
                )
            print(f"{vid}: done", file=sys.stderr)
    report = {
        "min_silence_s": a.min_silence,
        "live_fidelity": LIVE_FIDELITY,
        "sermons": ids,
        "arms": {
            n: {"artifact": k, "sha256": meta[n][1], "threshold": t, **aggregate(list(rows[n].values()))}
            for n, k, t in arms
        },
        "paired_vs_first": {
            n: compare(
                {s: per_sermon_values(r) for s, r in rows[arms[0][0]].items()},
                {s: per_sermon_values(r) for s, r in rows[n].items()},
                a.resamples,
            )
            for n, _, _ in arms[1:]
        },
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["arms"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

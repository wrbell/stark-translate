"""Long-form e2e cascade (DESIGN section 5): a STT candidate transcribes whole sermons, mwer aligns the text.

    python -m evals.e2e_cascade --set $D/mt_sermon_en_es/dev_v2.jsonl --candidate w16-ct2-live --out $D/x.jsonl

Per sermon, the audio is cut into non-overlapping chunks of 20-30 s by the energy-VAD planner
``evals.build_stt_sets.plan_chunks`` (cuts in the longest silence; no span is dropped). The cuts do not use
the gold timing; that is the point of the e2e cascade. The chunk texts are joined into one
hypothesis. The hypothesis is aligned with mwer (``evals.mwer_align.align_rows``) against ALL segments of the
sermon (rebuilt from the Deepgram transcript, as ``evals.build_mt_sets`` made them). Only then are the dev
rows kept: the dev set is a sample, and aligning to the sample alone would force every word into it.
A dev row whose ``src`` is not segment ``i`` of its id ``<vid>-<i>`` makes the sermon refused.
Long-form WER uses the Whisper normalizer (``evals.metrics_stt.get_normalizer``) and ``edit_distance``;
``mwer_align`` is used for the alignment only. Dev sets only.
Every dev sermon is in a Whisper training corpus. By default a sermon whose registry ``seen_in`` has a
``whisper_*`` corpus (or that is not in the registry) is refused. ``--allow-seen`` keeps them for an MT-only
diagnostic; the long-form WER is then not a clean STT comparison.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

from evals import test_ledger
from evals.build_mt_sets import segment_text, transcript_text
from evals.build_stt_sets import plan_chunks, read_wav
from evals.fill_src_asr import cut_clip, find_transcript
from evals.metrics_stt import edit_distance, get_normalizer
from evals.mwer_align import align_rows
from evals.splits import SERMON_REGISTRY
from evals.stt_candidates import get_candidate

SEGMENTATION = "mwer (evals.mwer_align) over all sermon segments"
CUTTING = "energy-vad plan_chunks"


def seen_corpora(vid: str, registry_path: Path = SERMON_REGISTRY) -> list[str] | None:
    """Whisper corpora (``whisper_*``) that saw the sermon; None if it is not in the registry."""
    for s in json.loads(Path(registry_path).read_text(encoding="utf-8"))["sermons"]:
        if s["id"] == vid:
            return [c for c in s.get("seen_in", []) if c.startswith("whisper_")]
    return None


def plan_spans(audio_path: str, win_s: float = 30.0) -> list[tuple[float, float]]:
    """VAD cuts in the longest silence, at most ``win_s`` long. No span is dropped (ratio and length floors 0)."""
    samples, sr = read_wav(Path(audio_path))
    spans = plan_chunks(samples, sr, max_len=win_s, min_speech_ratio=0.0, min_keep=0.0)
    return [(sp.start, sp.end) for sp in spans]


def audio_for(vid: str) -> tuple[str, float]:
    """(audio path, duration in s) of a sermon, from its Deepgram JSON."""
    tp = find_transcript(vid)
    if tp is None:
        raise FileNotFoundError(f"no transcript for {vid}")
    dg = json.loads(tp.read_text(encoding="utf-8"))
    if not dg.get("audio_path"):
        raise FileNotFoundError(f"no audio_path for {vid}")
    if dg.get("duration"):
        return dg["audio_path"], float(dg["duration"])
    import soundfile as sf

    return dg["audio_path"], float(sf.info(dg["audio_path"]).duration)


def sermon_segments(vid: str) -> list[str]:
    """All ordered segments of a sermon; row ``<vid>-<i>`` is segment ``i``."""
    tp = find_transcript(vid)
    if tp is None:
        raise FileNotFoundError(f"no transcript for {vid}")
    return segment_text(transcript_text(tp))


def transcribe_sermon(cand, audio_path: str, lang: str, win_s: float, tmpdir: str, batch: int = 8) -> str:
    """Cut the planned chunks to WAVs, transcribe them in batches, join the texts with spaces."""
    paths = []
    for k, (t0, t1) in enumerate(plan_spans(audio_path, win_s)):
        p = f"{tmpdir}/w{k:05d}.wav"
        cut_clip(audio_path, t0, t1, p)
        paths.append(p)
    texts: list[str] = []
    for i in range(0, len(paths), batch):
        texts += cand.transcribe(paths[i : i + batch], lang)
    return " ".join(t.strip() for t in texts if t and t.strip())


def longform_wer(ref_text: str, hyp_text: str, lang: str = "en") -> tuple[float, int, int]:
    """(WER, n ref words, n hyp words), both sides through the Whisper normalizer."""
    norm = get_normalizer(lang)
    r, h = norm(ref_text).split(), norm(hyp_text).split()
    return (edit_distance(r, h) / len(r) if r else 0.0), len(r), len(h)


def check_rows(rows: list[dict], segs: list[str]) -> str | None:
    """None if every row's src is its segment, else the reason."""
    for r in rows:
        i = int(r["id"].rsplit("-", 1)[1])
        if i >= len(segs) or segs[i] != r["src"]:
            return f"mismatch: {r['id']} src is not segment {i}"
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", required=True, help="MT dev set JSONL")
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--win-s", type=float, default=30.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit-sermons", type=int)
    ap.add_argument("--allow-seen", action="store_true", help="keep whisper-seen sermons (MT-only diagnostic)")
    ap.add_argument("--registry", default=str(SERMON_REGISTRY))
    ap.add_argument("--tmpdir", default="/mnt/e/tmp")
    a = ap.parse_args(argv)
    get_normalizer(a.lang)  # fail before the GPU pass if whisper_normalizer is missing in this venv
    test_ledger.enforce([a.set], release=False, tier="dev", system=f"e2e_cascade:{a.candidate}")
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"refusing: {out} exists")
    rows = [json.loads(x) for x in Path(a.set).read_text(encoding="utf-8").splitlines() if x.strip()]
    by_vid = collections.defaultdict(list)
    for r in rows:
        by_vid[r["id"].rsplit("-", 1)[0]].append(r)
    vids = sorted(by_vid)[: a.limit_sermons]
    cand = get_candidate(a.candidate)
    cand.load(a.device)
    kept, per, refused, stt_seen = [], {}, [], {}
    for vid in vids:
        seen = seen_corpora(vid, Path(a.registry))
        if seen is None or (seen and not a.allow_seen):
            why = "not in sermon registry" if seen is None else ", ".join(seen)
            refused.append({"vid": vid, "reason": f"stt-seen: {why}"})
            continue
        if seen:
            stt_seen[vid] = seen
        try:
            segs = sermon_segments(vid)
            why = check_rows(by_vid[vid], segs)
            if why:
                refused.append({"vid": vid, "reason": why})
                continue
            audio, _ = audio_for(vid)
        except FileNotFoundError as exc:
            refused.append({"vid": vid, "reason": str(exc)})
            continue
        t0 = time.time()
        with tempfile.TemporaryDirectory(dir=a.tmpdir) as tmp:
            hyp = transcribe_sermon(cand, audio, a.lang, a.win_s, tmp)
        aligned = align_rows(hyp, [{"id": f"{vid}-{i:04d}", "src": s} for i, s in enumerate(segs)])
        asr = {r["id"]: r["src_asr"] for r in aligned}
        kept += [{**r, "src_asr": asr[r["id"]]} for r in by_vid[vid]]
        w, nr, nh = longform_wer(" ".join(segs), hyp, a.lang)
        per[vid] = {"n_words_ref": nr, "n_words_hyp": nh, "wer": w, "seconds": round(time.time() - t0, 1)}
        print(f"{vid}: wer {w:.4f}", file=sys.stderr, flush=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    manifest = {
        "set": a.set,
        "out": str(out),
        "candidate": a.candidate,
        "describe": cand.describe(),
        "win_s": a.win_s,
        "lang": a.lang,
        "segmentation": SEGMENTATION,
        "cutting": CUTTING,
        "allow_seen": a.allow_seen,
        "n_in": len(rows),
        "n_out": len(kept),
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "per_sermon": per,
        "refused": refused,
    }
    if a.allow_seen:
        manifest["stt_seen"] = stt_seen
        if stt_seen:
            print("allow-seen: whisper-seen sermons kept; long-form WER is not a clean STT comparison", file=sys.stderr)
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "per_sermon"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""WER per live `stt_confidence` band on live VAD finals, with Deepgram words as the (silver) reference.

Input: a replay/soak OUT folder (`metrics/ab_metrics_*.csv`, one row per final) and the soak WAV sidecar
(`<wav>.json` from scripts/cuda/make_soak_audio.py). It answers: would a confidence floor on finals of more than
4 words drop speech or hallucination? Deepgram is a silver reference, not ground truth. Pure CPU, no model.

Sample mapping (checked against dry_run_ab.py and the 2 h soak): `sample_start` and `sample_end` count samples of the
replayed WAV at `sample_rate` (48000 under --audio-file, the replay clock rate), from sample 0 of the file with no
clip offset: t = sample / sample_rate seconds from the WAV start. The sidecar places source i at
[offset_s, offset_s + used_s]; the local time in the source is t - offset_s, and that is the Deepgram time. A final
that is not fully inside one source (it spans a source boundary or the gap) is flagged and excluded.

    python tools/live_conf_align.py OUT --sidecar WAV.json [--deepgram-dir DIR] [--pad 0] [--json out.json]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.stt_conf_bands import FLOORS, MIN_WORDS, band_of, band_report, floor_report

DEEPGRAM_DIR = Path("/mnt/d/Data/stt-data/deepgram_transcripts")


@dataclass
class Source:
    vid: str  # YouTube id at the end of the file stem
    start: float
    end: float
    offset: float


def parse_sources(sidecar: dict) -> list[Source]:
    out = []
    for s in sidecar["sources"]:
        stem = Path(s["path"]).stem
        out.append(Source(stem.rsplit("_", 1)[-1], s["offset_s"], s["offset_s"] + s["used_s"], s["offset_s"]))
    return out


def locate(t0: float, t1: float, sources: list[Source]) -> tuple[int | None, float | None, float | None, str | None]:
    """(source index, local start, local end, None) when the span is inside one source, else (None, None, None, flag)."""
    for i, s in enumerate(sources):
        if s.start <= t0 and t1 <= s.end:
            return i, t0 - s.offset, t1 - s.offset, None
    in_any = [s for s in sources if s.start <= t0 < s.end or s.start < t1 <= s.end]
    return None, None, None, "boundary" if in_any else "gap"


def ref_text(words: list[dict], lo: float, hi: float, pad: float = 0.0) -> str:
    """Deepgram words whose midpoint lies in [lo - pad, hi + pad]."""
    keep = [w for w in words if lo - pad <= (w["start"] + w["end"]) / 2 <= hi + pad]
    return " ".join(w.get("punctuated_word") or w["word"] for w in keep)


def read_finals(out: Path) -> list[dict]:
    files = sorted((out / "metrics").glob("ab_metrics_*.csv"))
    if not files:
        raise FileNotFoundError(f"{out}/metrics/ab_metrics_*.csv not found")
    with open(files[0], encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def load_deepgram(sources: list[Source], dg_dir: Path) -> dict[str, list[dict]]:
    words = {}
    for s in sources:
        hits = sorted(dg_dir.glob(f"*{s.vid}.deepgram.json"))
        if len(hits) != 1:
            raise FileNotFoundError(f"{dg_dir}: need exactly one *{s.vid}.deepgram.json, found {len(hits)}")
        words[s.vid] = json.loads(hits[0].read_text(encoding="utf-8"))["words"]
    return words


def _num(x) -> float | None:
    return float(x) if x not in (None, "") else None


def make_report(out: Path, sidecar: dict, dg_words: dict[str, list[dict]], pad: float = 0.0, norm=None) -> dict:
    """`norm` is the text normalizer; None means the repo normalizer (needs whisper_normalizer)."""
    from evals.metrics_stt import get_normalizer, segment_errors

    norm = norm or get_normalizer("en")
    sources = parse_sources(sidecar)
    rows = read_finals(out)
    recs, excluded, n_no_pos = [], {"boundary": 0, "gap": 0}, 0
    for r in rows:
        if not r.get("sample_start") or not r.get("sample_end"):
            n_no_pos += 1
            continue
        rate = float(r.get("sample_rate") or 48000)
        i, lo, hi, flag = locate(float(r["sample_start"]) / rate, float(r["sample_end"]) / rate, sources)
        if flag:
            excluded[flag] += 1
            continue
        ref = ref_text(dg_words[sources[i].vid], lo, hi, pad)
        hyp = r["english"]
        errs, n_ref = segment_errors(ref, hyp, norm)
        conf = _num(r.get("stt_confidence"))
        recs.append(
            {
                "chunk_id": r["chunk_id"], "conf": conf, "band": band_of(conf), "hyp_words": len(hyp.split()),
                "ref_words": n_ref, "errors": errs, "wer": errs / n_ref if n_ref else (0.0 if errs == 0 else 1.0),
                "live_suppressed": False, "hyp": hyp, "ref": ref, "t_start": float(r["sample_start"]) / rate,
            }
        )  # fmt: skip
    dropped = []
    for r in recs:
        floor = next((f for f in sorted(FLOORS) if r["conf"] is not None and r["conf"] <= f), None)
        if floor is not None and r["hyp_words"] > MIN_WORDS:
            dropped.append({k: r[k] for k in ("chunk_id", "conf", "wer", "hyp", "ref", "t_start")} | {"floor": floor})
    return {
        "n_finals": len(rows),
        "n_aligned": len(recs),
        "n_no_position": n_no_pos,
        "excluded": excluded,
        "n_empty_ref": sum(1 for r in recs if r["ref_words"] == 0),
        "pad_s": pad,
        "rule": f"drop when conf <= F and hyp words > {MIN_WORDS}",
        "pooled_wer": sum(r["errors"] for r in recs) / max(1, sum(r["ref_words"] for r in recs)),
        "bands": band_report(recs),
        "floors": floor_report(recs),
        "dropped": dropped,
    }


def render(rep: dict) -> str:
    f = lambda x: "-" if x is None else f"{x:.3f}"
    L = [
        f"finals {rep['n_finals']}, aligned {rep['n_aligned']}, excluded {rep['excluded']}, "
        f"no position {rep['n_no_position']}, empty reference {rep['n_empty_ref']}, "
        f"pooled WER {f(rep['pooled_wer'])}, pad {rep['pad_s']} s",
        "",
        "band        n   n>4w  WER pooled  WER clip median  n WER>=1",
    ]
    for b in rep["bands"]:
        L.append(
            f"{b['band']:<10} {b['n']:>4} {b['n_hyp_words_gt4']:>5}  {f(b['wer_corpus']):>10}  "
            f"{f(b['wer_clip']['median']):>15}  {b['n_wer_ge_1']:>8}"
        )
    L += ["", f"Floors ({rep['rule']}):", "F      n dropped  ref words lost  n WER>=1  n WER<=0.2"]
    for r in rep["floors"]:
        a = r["all_dropped"]
        L.append(
            f"{r['floor']:<6} {a['n']:>9}  {a['ref_words_lost']:>14}  {a['n_wer_ge_1']:>8}  {a['n_wer_le_0.2']:>12}"
        )
    L += ["", f"Finals a floor would drop ({len(rep['dropped'])}), smallest floor first:"]
    for d in sorted(rep["dropped"], key=lambda d: (d["floor"], d["conf"], d["chunk_id"])):
        L.append(f"- F={d['floor']} id={d['chunk_id']} t={d['t_start']:.1f}s conf={d['conf']} WER={d['wer']:.2f}")
        L += [f"    hyp: {d['hyp']}", f"    ref: {d['ref']}"]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", help="soak/replay OUT folder with metrics/ab_metrics_*.csv")
    ap.add_argument("--sidecar", required=True, help="the soak WAV sidecar (<wav>.json)")
    ap.add_argument("--deepgram-dir", default=str(DEEPGRAM_DIR))
    ap.add_argument("--pad", type=float, default=0.0, help="seconds added to both ends of the word-midpoint window")
    ap.add_argument("--json", help="write the full report here")
    a = ap.parse_args(argv)
    side = json.loads(Path(a.sidecar).read_text(encoding="utf-8"))
    words = load_deepgram(parse_sources(side), Path(a.deepgram_dir))
    rep = make_report(Path(a.out), side, words, a.pad)
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(render(rep), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

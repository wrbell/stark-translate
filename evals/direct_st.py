"""Direct speech translation arm (EN speech -> ES text), paired with the cascade run on the same segment ids.

    python -m evals.direct_st --set $D/mt_sermon_en_es/dev_v2.jsonl --ids-from $D/mt_sermon_en_es/dev_v2_cascade2.jsonl \
        --candidate canary-v2-ast-es --arm canary_ast --out $D/runs/canary_ast_20261221

The cascade (``cascade_v3``) cut each row's audio at the oracle span (Deepgram word times, ``evals.fill_src_asr``),
transcribed it, and translated the text. This tool cuts the same clip for each id of ``--ids-from``, one clip per call,
and writes the candidate's Spanish text as the hypothesis. The spans are found in ``--set`` (the full dev set that
``fill_src_asr`` read), so they equal the cascade's. Output: ``<out>/<arm>/sermon_en_es.jsonl`` (id, hyp, latency_ms) and
``meta.json``, the files ``evals.rebaseline score`` reads; score with STARK_MT_DEV_FILES="sermon_en_es=<ids-from file>".
The references are the Spanish ``refs`` of each row, so no alignment is needed. A paired id with no span or a gap above
``MAX_GAP_S`` stops the run (the pairing would break). Measurement only; dev sets only.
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
from evals.e2e_cascade import seen_corpora
from evals.fill_src_asr import MARGIN_S, MAX_GAP_S, SEGMENTATION, cut_clip, find_transcript, row_max_gaps, row_spans
from evals.gen_mt import VramSampler, percentile
from evals.stt_candidates import get_candidate


def read_rows(path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", required=True, help="full MT dev set (spans are found here)")
    ap.add_argument("--ids-from", required=True, help="paired set: the ids to translate (the cascade's set)")
    ap.add_argument("--candidate", default="canary-v2-ast-es")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--out", required=True, help="new run root")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, help="first N paired ids (smoke run)")
    ap.add_argument("--tmpdir", default="/mnt/e/tmp")
    a = ap.parse_args(argv)
    test_ledger.enforce([a.set, a.ids_from], release=False, tier="dev", system=f"direct_st:{a.candidate}")
    root = Path(a.out)
    if root.exists():
        raise SystemExit(f"refusing: {root} exists")
    want = [r["id"] for r in read_rows(a.ids_from)][: a.limit]
    full = {r["id"]: r for r in read_rows(a.set)}
    if [i for i in want if i not in full]:
        raise SystemExit(f"ids not in {a.set}: {[i for i in want if i not in full][:5]}")
    by_group = collections.defaultdict(list)
    for r in full.values():
        by_group[r["group"]].append(r)
    todo, problems, seen = [], [], {}
    for vid in sorted({full[i]["group"] for i in want}):
        tp = find_transcript(vid)
        dg = json.loads(tp.read_text(encoding="utf-8")) if tp else {}
        spans = row_spans(by_group[vid], dg) if tp else {}
        gaps = row_max_gaps(by_group[vid], dg) if tp else {}
        seen[vid] = seen_corpora(vid)
        for i in (i for i in want if full[i]["group"] == vid):
            if i not in spans:
                problems.append(f"{i}: no span")
            elif gaps[i] > MAX_GAP_S:
                problems.append(f"{i}: gap {gaps[i]:.2f} s")
            else:
                todo.append((i, dg["audio_path"], spans[i]))
    if problems:
        raise SystemExit(f"pairing would break ({len(problems)}): {problems[:5]}")
    cand = get_candidate(a.candidate)
    rows = []
    with VramSampler() as vram:  # nvidia-smi, from before the model loads
        cand.load(a.device)
        with tempfile.TemporaryDirectory(dir=a.tmpdir) as tmp:
            for n, (i, audio, (t0, t1)) in enumerate(todo, 1):
                cut_clip(audio, t0, t1, f"{tmp}/clip.wav")
                s = time.perf_counter()
                hyp = cand.transcribe([f"{tmp}/clip.wav"], a.lang)[0]
                rows.append({"id": i, "hyp": hyp, "latency_ms": round((time.perf_counter() - s) * 1000, 2)})
                if n % 50 == 0:
                    print(f"{n}/{len(todo)}", file=sys.stderr, flush=True)
    arm = root / a.arm
    arm.mkdir(parents=True)
    out = arm / "sermon_en_es.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    lat = [r["latency_ms"] for r in rows]
    meta = {
        "label": a.arm,
        "task": "direct-st",
        "candidate": cand.describe(),
        "set": a.set,
        "ids_from": a.ids_from,
        "ids_from_sha256": hashlib.sha256(Path(a.ids_from).read_bytes()).hexdigest(),
        "segmentation": SEGMENTATION,
        "margin_s": MARGIN_S,
        "max_gap_s": MAX_GAP_S,
        "batch": 1,
        "hyp_language": "es",
        "control_stt_seen": {v: s for v, s in seen.items() if s},
        "note": "measurement only; refs are the Spanish refs of each row; the control STT (W16) saw these sermons",
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "sets": {
            "sermon_en_es": {
                "n": len(rows),
                "errors": 0,
                "empty": sum(not r["hyp"].strip() for r in rows),
                "latency_ms_p50": percentile(lat, 50),
                "latency_ms_p95": percentile(lat, 95),
                "latency_ms_mean": sum(lat) / len(lat) if lat else None,
                "vram_peak_gb": vram.peak_gb,
            }
        },
        "vram_peak_gb": vram.peak_gb,
    }
    (arm / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items() if k != "sets"}), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

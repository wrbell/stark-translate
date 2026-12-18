"""One-clip NeMo repro: transcribe one clip with cuDNN on or off and record what happens.

Why: in the Phase 2 STT screen, parakeet-v3 and canary-v2 raised `RuntimeError: CUDA driver error:
unknown error` inside `F.conv2d` (FastConformer subsampling) on CUDA, also at batch 1. This run
tells whether cuDNN is the cause. One process per run, so the cuDNN switch is clean.
The 2026-12-18 run showed cuDNN is not the cause. `--expandable off` tests the next suspect: NeMo's
lhotse dataloader turns on PyTorch expandable segments (cuMemCreate/cuMemMap) on each transcribe call.

Run it with the stark-nemo python from `scripts/cuda/nemo_cudnn_repro.sh`. It writes one JSON file
(never overwrites) with status, exception class and first line, transcript, wall time, peak VRAM.
Exit code 0 means the JSON was written, whether the transcription worked or not.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SET = "/mnt/e/data/eval_v2/stt_en/dev_fresh/dev.jsonl"
DEFAULT_CLIP = "fresh26_8NArgUBnerM_0038"  # 10.4 s, mono, 16 kHz, English


def find_clip(set_path: str, clip_id: str) -> dict:
    """The row with `clip_id`: {id, audio, lang}. Audio files only; no microphone."""
    with open(set_path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                obj = json.loads(line)
                if obj.get("id") == clip_id:
                    return {"id": clip_id, "audio": obj.get("audio") or obj["src"], "lang": obj.get("lang", "en")}
    raise KeyError(f"clip {clip_id!r} not in {set_path}")


def disable_expandable_segments(dl_module, torch_module) -> None:
    """Stop NeMo turning on expandable segments, and set them off in the PyTorch allocator."""
    dl_module.maybe_set_cuda_expandable_segments = lambda enabled: None
    torch_module.cuda.memory._set_allocator_settings("expandable_segments:False")


def run_repro(cand, device: str, clip: dict, opts: dict, clock=time.perf_counter) -> dict:
    """Load, then transcribe one clip. Any exception is recorded, not raised."""
    rec: dict = {"candidate": cand.name, "clip": clip["id"], "audio": clip["audio"], "status": "ok"}
    t0 = clock()
    try:
        cand.load(device, batch_size=1, **opts)
        rec["load_s"] = round(clock() - t0, 2)
        t1 = clock()
        rec["transcript"] = cand.transcribe([clip["audio"]], clip["lang"])[0]
        rec["transcribe_s"] = round(clock() - t1, 2)
    except Exception as exc:  # the crash is the data
        rec["status"] = "error"
        rec["exception_class"] = type(exc).__name__
        rec["exception_first_line"] = (str(exc).splitlines() or [""])[0]
        rec["traceback_tail"] = traceback.format_exc().splitlines()[-12:]
    rec["wall_s"] = round(clock() - t0, 2)
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidate", required=True, choices=["parakeet-v3", "canary-v2"])
    ap.add_argument("--cudnn", required=True, choices=["on", "off"])
    ap.add_argument("--out-file", required=True, help="JSON path; the run stops if it exists")
    ap.add_argument("--set", default=DEFAULT_SET)
    ap.add_argument("--clip-id", default=DEFAULT_CLIP)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--expandable", default="nemo", choices=["nemo", "off"], help="nemo: leave NeMo's choice (on)")
    args = ap.parse_args(argv)

    out = Path(args.out_file)
    if out.exists():
        print(f"refusing to overwrite {out}", file=sys.stderr)
        return 3
    sys.path.insert(0, str(ROOT))
    import torch

    torch.backends.cudnn.enabled = args.cudnn == "on"
    if args.expandable == "off":
        from nemo.collections.common.data.lhotse import dataloader as nemo_dl

        disable_expandable_segments(nemo_dl, torch)
    from evals.run_stt_screen import VramPeak
    from evals.stt_candidates import get_candidate

    clip = find_clip(args.set, args.clip_id)
    cand = get_candidate(args.candidate)
    with VramPeak() as vram:
        rec = run_repro(cand, args.device, clip, {"nemo_batch_size": 1})
    rec.update(
        cudnn_requested=args.cudnn,
        expandable_requested=args.expandable,
        cudnn_enabled=bool(torch.backends.cudnn.enabled),
        cudnn_version=torch.backends.cudnn.version(),
        torch_version=torch.__version__,
        vram_peak_mib=vram.result.get("max_mib"),
        vram_delta_mib=vram.result.get("delta_mib"),
        candidate_opts=cand.describe(),
    )
    with open(out, "x", encoding="utf-8") as fh:  # "x": never overwrite
        json.dump(rec, fh, indent=2, ensure_ascii=False)
    print(f"{args.candidate} cudnn={args.cudnn}: {rec['status']} {rec.get('exception_first_line', '')} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

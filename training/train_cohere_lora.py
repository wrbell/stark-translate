"""LoRA fine-tune of Cohere Transcribe 2.0 (2B) on decontaminated sermon audio.

Data. The Whisper datasets on D: (`whisper_dataset_w17_mixed`) keep only a metadata.jsonl and a mel cache: the WAV
chunks were never written, and the chunk times are not stored. So the dataset only names the sermons. Text and audio
come from the Deepgram transcripts (`segments`: text, start, end, confidence) and the raw sermon WAV files. Every
row is checked against the sermon split registry (evals/splits.py). A dev or test sermon is dropped and counted.
The run refuses to start if one survives. A train slice is held out by sermon for loss monitoring.

Labels. The model has no `labels` helper for a prompt. The processor does: `apply_transcription_request(...,
tokenize=False)` renders the exact inference prompt (chat template: context, transcript, pnc, transcript mode,
language tag). We append the transcript and `<|endoftext|>` as the template does for an assistant turn, and call
`processor(audio=..., text=..., output_labels=True)`. It returns `decoder_input_ids` = tokens[:-1] and `labels` =
tokens[1:] with every prompt/special token except EOS set to -100. So only the transcript and EOS are in the loss,
and the prompt is the same as at inference (language tag per row).

Run (venv stark-hfasr): see /mnt/e/tmp/gpu_queue/cohere_lora_smoke.sh.tmp. Use --dry-run first (no model, no GPU).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
import time
from pathlib import Path

from evals import splits as sp

STT_DATA = Path("/mnt/d/Data/stt-data")
DEFAULT_DATASET = STT_DATA / "whisper_dataset_w17_mixed"
SAMPLE_RATE = 16000
LOCK_ENTRY = "cohere-transcribe-2.0"
# transformers 5.27 turns hub kernels on by default when the `kernels` package is installed, and model.train()
# then downloads unpinned kernels from the hub. Keep the torch code path: pinned and reproducible.
MODEL_LOAD_KWARGS = {"use_kernels": False}
HUB_KERNELS_ENV = ("USE_HUB_KERNELS", "NO")
# Rows without a sermon id are kept only when their `source` is one of these.
NONSERMON_SOURCES = ("bible", "hymn", "synthetic")
# Decoder-side linear layers: self-attention, cross-attention and the SwiGLU MLP of every decoder layer.
DECODER_TARGETS = r".*model\.decoder\.layers\.\d+\.(self_attn|encoder_attn)\.(q|k|v|o)_proj|.*model\.decoder\.layers\.\d+\.mlp\.(gate|up|down)_proj"
ENCODER_TARGETS = r".*model\.encoder\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|feed_forward\d?\.(gate|up|down)_proj)"


class LeakError(RuntimeError):
    """A dev or test sermon is in the training rows."""


def empty_counts() -> dict:
    return dict.fromkeys(("train", "dev", "test", "unregistered", "nosermon_dropped", "nosermon_kept"), 0)


def filter_rows(rows: list[dict], registry: sp.SermonRegistry) -> tuple[list[dict], dict]:
    """Keep train-sermon rows (and non-sermon rows of a known source). Count every class."""
    kept, counts = [], empty_counts()
    for row in rows:
        vid = sp.row_sermon_id(row)
        if vid is None:
            ok = row.get("source") in NONSERMON_SOURCES
            counts["nosermon_kept" if ok else "nosermon_dropped"] += 1
            if ok:
                kept.append(row)
            continue
        split = registry.split_of(vid) or "unregistered"
        counts[split] += 1
        if split == "train":
            kept.append(row)
    return kept, counts


def assert_no_leak(rows: list[dict], registry: sp.SermonRegistry) -> None:
    bad = sorted({v for r in rows if (v := sp.row_sermon_id(r)) and registry.split_of(v) in ("dev", "test")})
    if bad:
        raise LeakError(f"dev/test sermons in training rows: {bad}")


def split_val_sermons(ids: list[str], frac: float, seed: int) -> tuple[list[str], list[str]]:
    """(train ids, validation ids): the validation slice is whole sermons, never rows."""
    ordered = sorted(ids)
    random.Random(seed).shuffle(ordered)
    n_val = max(1, round(len(ordered) * frac)) if len(ordered) > 1 else 0
    return sorted(ordered[n_val:]), sorted(ordered[:n_val])


def build_segments(dg: dict, *, max_s=20.0, max_gap_s=1.0, min_s=1.0, min_chars=20, min_conf=0.85) -> list[dict]:
    """Merge neighbouring Deepgram utterances into clips of at most `max_s` seconds.

    A low-confidence or empty segment ends the current clip. A clip never spans it,
    because the audio there holds speech that has no label words.
    """
    out: list[dict] = []
    cur = None
    for s in dg.get("segments", []):
        text = s.get("text", "").strip()
        if (s.get("confidence") or 0) < min_conf or not text:
            if cur:
                out.append(cur)
            cur = None
            continue
        t0, t1 = float(s["start"]), float(s["end"])
        if cur and t0 - cur["end"] <= max_gap_s and t1 - cur["start"] <= max_s:
            cur["end"], cur["text"] = t1, f"{cur['text']} {text}"
            continue
        if cur:
            out.append(cur)
        cur = {"start": t0, "end": t1, "text": text}
    if cur:
        out.append(cur)
    return [s for s in out if min_s <= s["end"] - s["start"] <= max_s + 5 and len(s["text"]) >= min_chars]


def sample_val(rows: list[dict], n: int, seed: int) -> list[dict]:
    """Seeded sample of `n` rows spread evenly over all held-out sermons (round-robin)."""
    by_stem: dict[str, list[dict]] = {}
    for r in rows:
        by_stem.setdefault(r["stem"], []).append(r)
    rng = random.Random(seed)
    queues = []
    for stem in sorted(by_stem):
        q = list(by_stem[stem])
        rng.shuffle(q)
        queues.append(q)
    out: list[dict] = []
    for k in range(max((len(q) for q in queues), default=0)):
        out.extend(q[k] for q in queues if k < len(q))
    return out[: max(0, n)]


def val_sample_counts(rows: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["stem"]] = counts.get(r["stem"], 0) + 1
    return dict(sorted(counts.items()))


def checkpoint_dir(out: Path, step: int) -> Path:
    return Path(out) / f"adapter_step{step:05d}"


def training_prompt(prompt: str, transcript: str) -> str:
    """The chat template's assistant turn: transcript, then EOS."""
    return f"{prompt}{transcript}<|endoftext|>"


def sha256_of(path: Path) -> str:
    return sp.sha256_file(path)


def build_manifest(*, dataset, dataset_sha, registry_path, counts, excluded, **extra) -> dict:
    return {
        "dataset": str(dataset),
        "dataset_sha256": dataset_sha,
        "registry": str(registry_path),
        "registry_sha256": sha256_of(Path(registry_path)),
        "counts": counts,
        "excluded_sermon_ids": sorted(excluded),
        **extra,
    }


def stem_of(file_name: str) -> str:
    base = os.path.basename(file_name)
    return base[:-4].rsplit("_", 1)[0] if base.endswith(".wav") else base


def index_audio(roots: list[str]) -> dict[str, str]:
    idx: dict[str, str] = {}
    for p in sorted(q for r in roots for q in glob.glob(str(Path(r) / "**" / "*.wav"), recursive=True)):
        stem = Path(p).stem
        if stem in idx and os.path.getsize(idx[stem]) != os.path.getsize(p):
            raise SystemExit(f"two different audio files for {stem}: {idx[stem]} and {p}")
        idx.setdefault(stem, p)  # same file under two accent folders: take the first
    return idx


def prepare(args) -> tuple[list[dict], list[dict], dict]:
    registry = sp.load_sermon_registry()
    meta = Path(args.dataset) / "train" / "metadata.jsonl"
    rows = list(sp.iter_jsonl(meta))
    kept, counts = filter_rows(rows, registry)
    assert_no_leak(kept, registry)
    excluded = {v for r in rows if (v := sp.row_sermon_id(r)) and registry.split_of(v) in ("dev", "test")}
    stems = sorted({stem_of(r["file_name"]) for r in kept})
    audio = index_audio(args.audio_root)
    segments, missing = [], []
    for stem in stems:
        dg_path = Path(args.deepgram_dir) / f"{stem}.deepgram.json"
        if stem not in audio or not dg_path.exists():
            missing.append(stem)
            continue
        dg = json.loads(dg_path.read_text(encoding="utf-8"))
        for k, s in enumerate(build_segments(dg, max_s=args.max_clip_s, min_conf=args.min_conf)):
            segments.append(
                {"file_name": f"{stem}_{k:05d}.wav", "audio_path": audio[stem], "stem": stem, **s}
                | {"language": args.language}
            )
    assert_no_leak(segments, registry)  # final guard on the rows that reach the trainer
    train_ids, val_ids = split_val_sermons(sorted({s["stem"] for s in segments}), args.val_frac, args.seed)
    val_set = set(val_ids)
    val = [s for s in segments if s["stem"] in val_set]
    train = [s for s in segments if s["stem"] not in val_set]
    hours = round(sum(s["end"] - s["start"] for s in train) / 3600, 2)
    manifest = build_manifest(
        dataset=args.dataset,
        dataset_sha=sha256_of(meta),
        registry_path=sp.SERMON_REGISTRY,
        counts={**counts, "dataset_rows": len(rows), "rows_kept": len(kept), "sermons_kept": len(stems)},
        excluded=excluded,
        sermons_missing_audio_or_deepgram=sorted(missing),
        segments_train=len(train),
        segments_val=len(val),
        hours_train=hours,
        val_sermons=val_ids,
        seed=args.seed,
        args={k: str(v) for k, v in vars(args).items()},
    )
    return train, val, manifest


def load_clip(row: dict):
    import numpy as np
    import soundfile as sf

    info = sf.info(row["audio_path"])
    sr = info.samplerate
    data, _ = sf.read(
        row["audio_path"], start=int(row["start"] * sr), stop=int(row["end"] * sr), dtype="float32", always_2d=True
    )
    mono = data.mean(axis=1)
    if sr != SAMPLE_RATE:
        n = round(len(mono) * SAMPLE_RATE / sr)
        mono = np.interp(np.linspace(0, len(mono) - 1, n), np.arange(len(mono)), mono).astype(np.float32)
    return mono


class Collator:
    def __init__(self, processor, mode: str):
        self.processor, self.mode, self._prompts = processor, mode, {}

    def prompt(self, lang: str) -> str:
        if lang not in self._prompts:
            self._prompts[lang] = self.processor.apply_transcription_request(
                [[0.0] * 16], language=lang, transcript_mode=self.mode, tokenize=False
            )[0]
        return self._prompts[lang]

    def __call__(self, batch: list[dict]):
        audio = [load_clip(r) for r in batch]
        text = [training_prompt(self.prompt(r["language"]), r["text"]) for r in batch]
        inputs = self.processor(audio=audio, text=text, output_labels=True, sampling_rate=SAMPLE_RATE)
        inputs.pop("audio_chunk_index", None)
        return inputs


def _log(fh, **kw):
    fh.write(json.dumps(kw) + "\n")
    fh.flush()


def train(args, train_rows, val_rows) -> None:
    os.environ.setdefault(*HUB_KERNELS_ENV)
    import torch
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    from evals.stt_candidates.base import resolve_snapshot

    torch.manual_seed(args.seed)
    path = resolve_snapshot(LOCK_ENTRY, True)
    processor = AutoProcessor.from_pretrained(path)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(path, dtype=torch.bfloat16, **MODEL_LOAD_KWARGS).to("cuda")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    targets = DECODER_TARGETS + (("|" + ENCODER_TARGETS) if args.include_encoder else "")
    cfg = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.05, target_modules=targets, bias="none")
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, args.warmup)) * max(0.05, 1 - s / max(1, args.max_steps))
    )
    col = Collator(processor, args.transcript_mode)
    gen = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        train_rows, batch_size=args.batch_size, shuffle=True, collate_fn=col, num_workers=2, generator=gen
    )
    val_sample = sample_val(val_rows, args.val_max, args.seed)
    vloader = DataLoader(val_sample, batch_size=args.batch_size, collate_fn=col, num_workers=2)

    def to_dev(b):
        return {k: v.to("cuda") for k, v in b.items()}

    def val_loss() -> float:
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for b in vloader:
                tot += float(model(**to_dev(b)).loss)
                n += 1
        model.train()
        return tot / max(1, n)

    out = Path(args.out)
    log = (out / "train_log.jsonl").open("a", encoding="utf-8")
    _log(log, val_sample_rows=len(val_sample), val_sample_by_sermon=val_sample_counts(val_sample))
    model.train()
    step, micro, t0, run = 0, 0, time.time(), 0.0
    while step < args.max_steps:
        for b in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**to_dev(b)).loss / args.grad_accum
            loss.backward()
            run += float(loss)
            micro += 1
            if micro % args.grad_accum:
                continue
            gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            _log(log, step=step, loss=round(run, 5), lr=sched.get_last_lr()[0], grad_norm=round(gn, 4),
                 s_per_step=round((time.time() - t0) / step, 3),
                 vram_gib=round(torch.cuda.max_memory_reserved() / 2**30, 2))  # fmt: skip
            run = 0.0
            if step % args.eval_every == 0 or step == args.max_steps:
                _log(log, step=step, val_loss=round(val_loss(), 5))
                model.save_pretrained(checkpoint_dir(out, step))
            if step >= args.max_steps:
                break
    model.save_pretrained(out / "adapter")
    _log(log, step=step, done=True)


def dry_batches(args, train_rows) -> None:
    """Build two batches with the processor only (no model, no GPU) and print their shapes."""
    try:
        from transformers import AutoProcessor

        from evals.stt_candidates.base import resolve_snapshot

        processor = AutoProcessor.from_pretrained(resolve_snapshot(LOCK_ENTRY, True))
        col = Collator(processor, args.transcript_mode)
        for i in range(2):
            b = col(train_rows[i * 2 : i * 2 + 2])
            print("batch", i, {k: tuple(v.shape) for k, v in b.items()})
            lab = b["labels"][0]
            kept = lab[lab != -100]
            print("  supervised tokens row0:", processor.tokenizer.convert_ids_to_tokens(kept.tolist())[:6], "...")
            print("  prompt row0:", processor.tokenizer.convert_ids_to_tokens(b["decoder_input_ids"][0][:8].tolist()))
    except Exception as exc:
        print(f"batch build skipped: {type(exc).__name__}: {exc}")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--dataset", default=str(DEFAULT_DATASET), help="Whisper audiofolder dir (its metadata names the sermons)"
    )
    p.add_argument("--deepgram-dir", default=str(STT_DATA / "deepgram_transcripts"))
    p.add_argument(
        "--audio-root",
        action="append",
        help="dir searched for <stem>.wav, repeatable (default: stark_data/raw, sorted)",
    )
    p.add_argument("--out", required=True)
    p.add_argument("--max-steps", type=int, default=4000, help="optimizer steps")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--seed", type=int, default=20261219)
    p.add_argument("--val-frac", type=float, default=0.03, help="share of train sermons held out for loss")
    p.add_argument("--val-max", type=int, default=200, help="validation clips per eval")
    p.add_argument("--max-clip-s", type=float, default=20.0)
    p.add_argument("--min-conf", type=float, default=0.85)
    p.add_argument("--language", default="en", help="tag for rows without a language field")
    p.add_argument("--transcript-mode", default="verbatim", choices=("verbatim", "clean"))
    p.add_argument("--include-encoder", action="store_true", help="also adapt the encoder (default: frozen)")
    p.add_argument("--dry-run", action="store_true", help="CPU: filter, count, build 2 batches; no model, no output")
    p.add_argument("--smoke", action="store_true", help="50 steps, eval every 25, 50 validation clips")
    a = p.parse_args(argv)
    a.audio_root = a.audio_root or [str(STT_DATA / "stark_data" / "raw"), str(STT_DATA / "sorted")]
    if a.smoke:
        a.max_steps, a.eval_every, a.val_max = 50, 25, 50
    return a


def main(argv=None) -> int:
    args = parse_args(argv)
    out = Path(args.out)
    if out.exists():
        sys.exit(f"refusing: {out} exists")
    train_rows, val_rows, manifest = prepare(args)
    print(json.dumps({k: v for k, v in manifest.items() if k != "args"}, indent=1))
    if args.dry_run:
        dry_batches(args, train_rows)
        return 0
    out.mkdir(parents=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    train(args, train_rows, val_rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Run one STT candidate over an Eval v2 STT set. GPU job: the orchestrator runs it.

    python -m evals.run_stt_screen --candidate cohere-nano --set $STARK_EVAL_DATA/stt_es/common_voice_test.jsonl \
        --out /mnt/e/data/stt_screen/cohere-nano [--device cuda] [--batch-size 8] [--limit 200]
        [--opt key=value ...] [--stream-ms 160 560 1120 --stream-limit 40]

Input rows: the `evals/schema.py` segment (`id`, `src` = audio path, `refs`, `lang_pair`,
`group`; an optional `lang` wins over `lang_pair`), or a simple row {id, audio, ref, lang, group}.

Output files in `--out`, with `<tag>` = `<candidate>__<set name>`:
  <tag>.jsonl          {"id", "hyp"}: the system file for `python -m evals.run --task stt --system ...`
  <tag>.set.jsonl      the rows that were run (a subset when --stride or --limit is set); score against this
  <tag>.clips.jsonl    per clip, quality pass: batch_latency_ms (batch time / batch size), audio_s, lang, lang_id
  <tag>.latency_b1.jsonl  per clip, latency pass: latency_ms, audio_s (batch 1, same sample for every candidate)
  <tag>.summary.json   n, quality-pass RTF, `latency_b1` (p50/p95/RTF), `decoding`, VRAM peak, versions;
                       `stride_warning` when --stride is above 1
  <tag>@<ms>ms.jsonl, <tag>@<ms>ms.events.jsonl   streaming runs: final text, and the events that
                       `evals.metrics_stream` reads (partial, final, speech_start, speech_end)

Two passes. The quality pass (WER, term recall) may batch; its per-clip time is the batch time divided
by the batch size and is NOT a latency to compare. The latency pass is the same for every candidate and
the control: batch size 1, one clip at a time, after a warm-up, on a seeded sample (`--latency-n`,
`--latency-seed`) of the rows. It reports p50/p95 per clip and RTF = compute seconds / audio seconds
(below 1 is faster than real time). Compare candidates only on `latency_b1`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

from evals import test_ledger

ROOT = Path(__file__).resolve().parents[1]


class SetError(ValueError):
    pass


def load_rows(path: str | Path) -> list[dict]:
    """Read a set. Duplicate ids are an error: outputs are keyed by id."""
    rows, seen = [], set()
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            audio = obj.get("audio") or obj.get("src")
            refs = obj.get("refs")
            ref = obj.get("ref") if "ref" in obj else (refs[0] if refs else "")
            lang = obj.get("lang") or (obj.get("lang_pair") or "").split("-")[0]
            if not obj.get("id") or not audio or not lang:
                raise SetError(f"{path}:{n}: need id, audio (or src) and lang (or lang_pair)")
            if obj["id"] in seen:
                raise SetError(f"{path}:{n}: duplicate id {obj['id']!r}; outputs are keyed by id")
            seen.add(obj["id"])
            rows.append(
                {
                    "id": obj["id"],
                    "audio": audio,
                    "ref": ref,
                    "lang": lang,
                    "group": obj.get("group"),
                    "stratum": obj.get("stratum"),
                    "raw": line.rstrip("\n"),
                }
            )
    if not rows:
        raise SetError(f"{path}: empty set")
    return rows


def parse_opts(items: list[str]) -> dict:
    opts: dict = {}
    for item in items or []:
        key, _, val = item.partition("=")
        try:
            opts[key] = json.loads(val)
        except json.JSONDecodeError:
            opts[key] = val
    return opts


def audio_seconds(path: str) -> float:
    import soundfile as sf

    info = sf.info(path)
    return info.frames / info.samplerate


class VramPeak:
    """Peak GPU memory from nvidia-smi, sampled in a thread (torch counters miss non-torch memory).

    `baseline_mib` is the use before the model loads; `delta_mib` is peak minus baseline. Any other
    process on the GPU adds to both, so run the screens with no other GPU job.

    `baseline_mib` (optional) fixes the baseline instead of reading it on enter.
    `mark()` and `window(start_id, end_id)` give the peak of a sub-window from the same samples.
    """

    def __init__(self, interval_s: float = 0.2, sampler_cls=None, used_fn=None, baseline_mib: int | None = None):
        if sampler_cls is None:
            try:
                sys.path.insert(0, str(ROOT))
                from scripts.benchmarks.vram_sampler import VramSampler as sampler_cls
                from scripts.benchmarks.vram_sampler import nvidia_smi_used_mib as used_fn
            except ImportError:
                sampler_cls = None
        self._s = sampler_cls(interval_s=interval_s) if sampler_cls else None
        self._used = used_fn
        self.interval_s = interval_s
        self._fixed_baseline = baseline_mib
        self._baseline = 0
        self.result: dict = {"available": False}

    def __enter__(self):
        if self._s:
            if self._fixed_baseline is not None:
                self._baseline = self._fixed_baseline
            else:
                self._baseline = self._used() if self._used else 0
            self._s.start()
        return self

    def mark(self) -> int:
        """Id of a mark (its sample count and time); 0 when no sampler is available."""
        return self._s.mark() if self._s else 0

    def window(self, start: int, end: int | None = None) -> dict:
        """Peak of the samples between two marks, with this run's baseline (one sampler thread)."""
        r = self._s.window(start, end) if self._s else {}
        return {
            "available": r.get("n_samples", 0) > 0,
            **r,
            "baseline_mib": self._baseline,
            "delta_mib": max(0, r.get("max_mib", 0) - self._baseline),
        }

    def __exit__(self, *exc):
        if self._s:
            r = self._s.stop()
            peak = r.get("max_mib", 0)
            self.result = {
                "available": r.get("n_samples", 0) > 0,
                **r,
                "baseline_mib": self._baseline,
                "delta_mib": max(0, peak - self._baseline),
            }
        return False


B1_MIN_SAMPLES = 10
VRAM_INTERVAL_S = 0.2  # one sampler interval for the whole run and the batch-1 pass
# 2: latency_b1.vram uses the whole run's pre-load baseline and has batch1_valid
# 3: latency_b1.vram comes from the whole-run sampler's samples inside the batch-1 window (one sampler thread)
# 4: latency_b1.vram adds sampling health (n_failed, elapsed_s, interval_s, expected_samples, mode);
#    batch1_valid also needs n_samples >= half of expected_samples; one nvidia-smi -lms child
# 5: vram.load is the load window (marks around candidate.load, before any cache release): max_mib,
#    delta_mib against the same pre-load baseline, n_samples. The gate input is max(load, batch-1) delta.
VRAM_SCHEMA = 5


def batch1_vram_valid(result: dict, preload_baseline: int) -> bool:
    """True when the batch-1 footprint is usable.

    Needs the pre-load baseline (not 0) and enough samples: at least B1_MIN_SAMPLES and, when the
    expected count is known, half of it.
    """
    expected = result.get("expected_samples")
    need = max(B1_MIN_SAMPLES, 0.5 * expected) if expected else B1_MIN_SAMPLES
    return (
        result.get("n_samples", 0) >= need and preload_baseline > 0 and result.get("baseline_mib") == preload_baseline
    )


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, round(q / 100 * (len(s) - 1)))]


def run_offline(cand, rows: list[dict], batch_size: int, clock=time.perf_counter) -> tuple[list[dict], dict]:
    """Transcribe all rows. Returns (per-clip records, totals)."""
    recs: list[dict] = []
    compute = 0.0
    by_lang: dict[str, list[dict]] = {}
    for r in rows:
        by_lang.setdefault(r["lang"], []).append(r)
    warmed = False
    for lang, items in by_lang.items():
        for i in range(0, len(items), batch_size):
            batch = items[i : i + batch_size]
            paths = [b["audio"] for b in batch]
            if not warmed:
                cand.transcribe(paths, lang)  # warm-up: CUDA kernels, caches
                warmed = True
            t0 = clock()
            hyps = cand.transcribe(paths, lang)
            dt = clock() - t0
            compute += dt
            ids = list(getattr(cand, "lang_ids", [])) or [None] * len(batch)
            extras = list(getattr(cand, "extras", []))
            if len(extras) != len(batch):
                extras = [{}] * len(batch)  # an adapter without extra fields
            for b, h, lid, ex in zip(batch, hyps, ids, extras, strict=True):
                recs.append(
                    {
                        **ex,
                        "id": b["id"],
                        "hyp": h,
                        "lang": lang,
                        "lang_id": lid,
                        "batch_latency_ms": dt * 1000 / len(batch),
                        "audio_s": audio_seconds(b["audio"]),
                    }
                )
    order = {r["id"]: n for n, r in enumerate(rows)}
    recs.sort(key=lambda r: order[r["id"]])
    return recs, {"compute_s": compute}


def latency_sample(rows: list[dict], n: int, seed: int = 0) -> list[dict]:
    """A fixed seeded sample, in set order. The same rows give the same clips for every candidate."""
    if n >= len(rows):
        return list(rows)
    keep = set(random.Random(seed).sample(range(len(rows)), n))
    return [r for i, r in enumerate(rows) if i in keep]


def release_cached_cuda() -> int | None:
    """Give the PyTorch CUDA cache back to the driver, so a later nvidia-smi peak does not count a freed batch-8 pool.

    Returns the PyTorch reserved MiB before the release (None without torch+cuda).
    CTranslate2 has no equivalent call and keeps its own pools; this releases only PyTorch's.
    """
    torch = sys.modules.get("torch")  # never import torch here: CPU and CT2-only runs stay torch-free
    if torch is not None and torch.cuda.is_available():
        reserved_fn = getattr(torch.cuda, "memory_reserved", None)
        reserved = int(reserved_fn() // (1024 * 1024)) if reserved_fn else None
        gc.collect()  # free Python-held tensors first, so empty_cache can return their blocks
        torch.cuda.empty_cache()
        return reserved
    return None


def run_latency_pass(cand, rows: list[dict], n: int = 100, seed: int = 0, clock=time.perf_counter) -> dict:
    """Batch size 1, one clip at a time, after a warm-up (two untimed runs of the first clip)."""
    sample = latency_sample(rows, n, seed)
    recs: list[dict] = []
    for k, r in enumerate(sample):
        if k == 0:
            for _ in range(2):
                cand.transcribe([r["audio"]], r["lang"])
        t0 = clock()
        cand.transcribe([r["audio"]], r["lang"])
        recs.append({"id": r["id"], "latency_ms": (clock() - t0) * 1000, "audio_s": audio_seconds(r["audio"])})
    lat = [x["latency_ms"] for x in recs]
    audio_s = sum(x["audio_s"] for x in recs)
    # the ordered clip ids (row "id"): same n/seed/set on other rows (stride, limit) times other clips
    ids = hashlib.sha256("\n".join(str(x["id"]) for x in recs).encode()).hexdigest()
    return {
        "n": len(recs),
        "seed": seed,
        "clip_ids_sha256": ids,
        "batch_size": 1,
        "latency_ms": {"p50": _pct(lat, 50), "p95": _pct(lat, 95), "mean": statistics.fmean(lat) if lat else None},
        "rtf": (sum(lat) / 1000 / audio_s) if audio_s else None,
        "clips": recs,
    }


def lang_id_accuracy(recs: list[dict]) -> dict | None:
    """Share of clips whose detected language (first two letters) equals the set language."""
    seen = [r for r in recs if r.get("lang_id")]
    if not seen:
        return None
    ok = sum(1 for r in seen if r["lang_id"].lower()[:2] == r["lang"].lower()[:2])
    return {"n": len(seen), "accuracy": ok / len(seen)}


def summarize(cand, recs: list[dict], compute_s: float, vram: dict, args, extra: dict | None = None) -> dict:
    audio_s = sum(r["audio_s"] for r in recs)
    lat = [r["batch_latency_ms"] for r in recs]
    return {
        "candidate": cand.name,
        "describe": cand.describe(),
        "set": str(args.set),
        "n": len(recs),
        "audio_s": audio_s,
        "compute_s": compute_s,
        "rtf": compute_s / audio_s if audio_s else None,
        "quality_pass_batch_latency_ms": {
            "p50": _pct(lat, 50),
            "p95": _pct(lat, 95),
            "note": "batch time / batch size; not comparable between candidates; use latency_b1",
        },
        "batch_size": args.batch_size,
        "decoding": {
            "quality_batch_size": args.batch_size,
            "latency_batch_size": 1,
            **cand.decoding(),
        },
        "vram": vram,
        "lang_id": lang_id_accuracy(recs),
        "git": _git(),
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **(extra or {}),
    }


def _git() -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def run_stream(cand, rows: list[dict], chunk_ms: int, limit: int | None) -> tuple[list[dict], list[dict]]:
    """Simulated live input. Returns (final texts as {id, hyp}, events for evals.metrics_stream)."""
    finals, events = [], []
    for r in rows[:limit] if limit else rows:
        res = cand.transcribe_stream(r["audio"], chunk_ms, r["lang"])
        for e in res["events"]:
            events.append({**e, "utterance_id": r["id"]})
        finals.append({"id": r["id"], "hyp": res["text"]})
    return finals, events


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--set", required=True, help="STT set JSONL")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", help="set name for file names (default: file stem)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--stride", type=int, default=1, help="every Nth row (spreads a subset over all sermons)")
    ap.add_argument("--latency-n", type=int, default=100, help="clips in the batch-1 latency pass (0 = skip)")
    ap.add_argument("--latency-seed", type=int, default=0, help="seed of the latency clip sample")
    ap.add_argument("--limit", type=int, help="first N rows after the stride (smoke runs)")
    ap.add_argument("--opt", action="append", default=[], help="adapter option key=value (JSON values)")
    ap.add_argument(
        "--stream-ms", type=int, nargs="*", default=[], help="streaming chunk sizes (candidates that stream)"
    )
    ap.add_argument("--stream-limit", type=int, default=40, help="clips per streaming run")
    ap.add_argument("--no-offline", action="store_true", help="skip the offline pass")
    ap.add_argument("--release", action="store_true", help="allow a test set; the run is logged in the test ledger")
    args = ap.parse_args(argv)
    test_ledger.enforce([args.set], release=args.release, tier="screen", system=args.candidate, flag="--release")

    from evals.stt_candidates import get_candidate

    rows = load_rows(args.set)
    total_rows = len(rows)
    rows = rows[:: max(1, args.stride)]
    if args.limit:
        rows = rows[: args.limit]
    tag = f"{args.candidate}__{args.name or Path(args.set).stem}"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cand = get_candidate(args.candidate)
    with VramPeak(interval_s=VRAM_INTERVAL_S) as vram:
        load_m0 = vram.mark()
        cand.load(args.device, batch_size=args.batch_size, **parse_opts(args.opt))
        load_vram = vram.window(load_m0, vram.mark())  # before any cache release: the load peak is the point
        recs, totals = run_offline(cand, rows, args.batch_size) if not args.no_offline else ([], {"compute_s": 0.0})
        lat_b1 = None
        if args.latency_n > 0:  # a separate peak: the batch-1 footprint, not the batch-8 quality pass
            reserved_before = release_cached_cuda()
            # one sampler thread: the batch-1 footprint is the whole-run samples taken inside this pass
            m0 = vram.mark()
            lat_b1 = run_latency_pass(cand, rows, args.latency_n, args.latency_seed)
            lat_b1["stride"], lat_b1["limit"] = args.stride, args.limit
            b1_vram = vram.window(m0, vram.mark())
            lat_b1["vram"] = {
                **b1_vram,
                "reserved_before_mib": reserved_before,
                "batch1_valid": batch1_vram_valid(b1_vram, vram._baseline),
            }
        stream_results = {}
        for ms in args.stream_ms:
            if not getattr(cand, "supports_stream", False):
                raise SystemExit(f"{args.candidate} has no streaming mode")
            stream_results[ms] = run_stream(cand, rows, ms, args.stream_limit)
    (out / f"{tag}.set.jsonl").write_text("\n".join(r["raw"] for r in rows) + "\n", encoding="utf-8")
    if recs:
        write_jsonl(out / f"{tag}.jsonl", [{"id": r["id"], "hyp": r["hyp"]} for r in recs])
        write_jsonl(out / f"{tag}.clips.jsonl", [{k: v for k, v in r.items() if k != "hyp"} for r in recs])
    for ms, (finals, events) in stream_results.items():
        write_jsonl(out / f"{tag}@{ms}ms.jsonl", finals)
        write_jsonl(out / f"{tag}@{ms}ms.events.jsonl", events)
    vram.result["load"] = load_vram
    extra: dict = {
        "vram_schema": VRAM_SCHEMA,
        "stream_ms": list(stream_results),
        "stride": args.stride,
        "set_rows_total": total_rows,
    }
    if lat_b1:
        write_jsonl(out / f"{tag}.latency_b1.jsonl", lat_b1.pop("clips"))
        extra["latency_b1"] = lat_b1
    if args.stride > 1:
        extra["stride_warning"] = (
            f"SMOKE RUN: --stride {args.stride} used {len(rows)} of {total_rows} rows; "
            "not a screen result. Rerun with stride 1."
        )
        print(f"WARNING: {extra['stride_warning']}", file=sys.stderr)
    summary = summarize(cand, recs, totals["compute_s"], vram.result, args, extra)
    (out / f"{tag}.summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(
        f"{tag}: n={summary['n']} rtf={summary['rtf']} vram_peak_mib={vram.result.get('max_mib')} delta_mib={vram.result.get('delta_mib')} -> {out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

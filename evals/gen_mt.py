"""Generate MT system outputs for Eval v2 through the production prompt path.

    python -m evals.gen_mt --set $STARK_EVAL_DATA/mt_sermon_en_es/dev.jsonl --out arm/en_es.jsonl \
        --server-url http://127.0.0.1:8090 --model models/gemma-4-e4b-it-q4km.gguf

    # Start and stop the server here, sample VRAM, and run several sets in one load:
    python -m evals.gen_mt --serve --server-bin $LLAMA/llama-server --model m.gguf \
        --set a.jsonl --out arm/a.jsonl --set b.jsonl --out arm/b.jsonl

Each source goes through `LlamaCppEngine.translate` (one request at a time, no previous-
segment context, `enable_thinking: false`), the same call as the live CUDA pipeline. The
server flags are those of `start_server.sh` (`-ngl 999 -c 512 -ctk q8_0 -ctv q8_0`).
The output is JSONL in the `evals/schema.py` format ({"id", "hyp"}) with an extra
`latency_ms` per line. A `.meta.json` file next to it records the server build, the model
sha256, latency percentiles and the peak VRAM. A set is either an Eval v2 set (`lang_pair`)
or a term file (`dir`). A rerun skips ids that are already in the output file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

from evals import glossary_prompt, test_ledger

# --cache-ram 0: no host prompt cache. Its saves stalled requests by 1-2.4 s (GPU job 128, 2026-12-20,
# llama_stall_diag_20261220); outputs were identical with and without it (200/200).
SERVER_FLAGS = ["-ngl", "999", "-c", "512", "-ctk", "q8_0", "-ctv", "q8_0", "--cache-ram", "0"]
WARMUP = (("Hello.", "en", "es"), ("The Lord is my shepherd.", "en", "es"), ("Dios es amor.", "es", "en"))


def read_items(path, exclude_splits=("test",), only_smoke=False, lang_pair=None, src_field="src"):
    """Read an Eval v2 set or a term file. Return dicts with id, src, lang_pair.

    Term rows that belong to an excluded split (default: test) are dropped: this lane
    never touches test data.
    """
    items = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            o = json.loads(line)
            if o.get("split") in exclude_splits:
                continue
            if only_smoke and not o.get("smoke"):
                continue
            pair = o.get("lang_pair") or o.get("dir")
            if pair not in ("en-es", "es-en"):
                raise ValueError(f"{path}: item {o.get('id')!r} has no valid lang_pair/dir")
            if lang_pair and pair != lang_pair:
                continue
            if src_field not in o:
                raise ValueError(f"{path}: item {o.get('id')!r} has no {src_field!r} field")
            items.append({"id": o["id"], "src": o[src_field], "lang_pair": pair})
    if not items:
        raise ValueError(f"{path}: no items after filtering")
    return items


def src_field_for(specs, path):
    """Pick the source field of one set. A spec is `FIELD` (every set) or `PATH=FIELD` (that --set only)."""
    field = "src"
    for spec in specs or ():
        target, sep, name = spec.rpartition("=")
        if not sep:
            field = name
        elif target == str(path):
            return name
    return field


def percentile(values, q):
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * q / 100
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def sha256_file(path, cache_path=None):
    """sha256 of a file. Cached by path, size and mtime, because a GGUF is 3 to 8 GB."""
    p = Path(path).resolve()
    st = p.stat()
    key = f"{p}|{st.st_size}|{int(st.st_mtime)}"
    cache = {}
    if cache_path and Path(cache_path).exists():
        cache = json.loads(Path(cache_path).read_text())
    if key in cache:
        return cache[key]
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for block in iter(lambda: fh.read(8 << 20), b""):
            h.update(block)
    if cache_path:
        cache[key] = h.hexdigest()
        Path(cache_path).write_text(json.dumps(cache, indent=1))
    return h.hexdigest()


def server_build(server_bin):
    """Return the version line of a llama-server binary, for example '9022 (d8794eecd)'."""
    r = subprocess.run([server_bin, "--version"], capture_output=True, text=True, timeout=60)
    m = re.search(r"version:\s*(.+)", r.stdout + r.stderr)
    return m.group(1).strip() if m else "unknown"


def generate(engine, items, out_path, warmup=True, on_progress=None, now=time.perf_counter):
    """Translate items one at a time. Append to `out_path`. Return the run statistics."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                o = json.loads(line)
                done[o["id"]] = o
    if warmup:
        for text, s, t in WARMUP:
            engine.translate(text, source_lang=s, target_lang=t)
    errors = 0
    with open(out_path, "a", encoding="utf-8") as fh:
        for n, it in enumerate(items, 1):
            if it["id"] in done:
                continue
            src, tgt = it["lang_pair"].split("-")
            t0 = now()
            try:
                res = engine.translate(it["src"], source_lang=src, target_lang=tgt)
                hyp, err = res.text or "", None
            except Exception as exc:  # a failed request is data: the metric sees an empty output
                hyp, err = "", str(exc)[:200]
                errors += 1
            row = {"id": it["id"], "hyp": hyp, "latency_ms": round((now() - t0) * 1000, 2)}
            if err:
                row["error"] = err
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            done[it["id"]] = row
            if on_progress:
                on_progress(n, len(items))
    rows = [done[i["id"]] for i in items]
    lat = [r["latency_ms"] for r in rows if not r.get("error")]
    return {
        "n": len(rows),
        "errors": sum(1 for r in rows if r.get("error")),
        "empty": sum(1 for r in rows if not r["hyp"].strip()),
        "latency_ms_p50": percentile(lat, 50),
        "latency_ms_p95": percentile(lat, 95),
        "latency_ms_mean": statistics.fmean(lat) if lat else None,
    }


def gpu_used_mib():
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True
    )
    return int(r.stdout.strip().splitlines()[0])


class VramSampler:
    """Sample total GPU memory with nvidia-smi (not torch). `peak` is the peak above the idle baseline."""

    def __init__(self, interval=0.5, probe=gpu_used_mib):
        self.interval, self.probe = interval, probe
        self.baseline = probe()
        self.max_used = self.baseline
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                self.max_used = max(self.max_used, self.probe())
            except Exception:
                pass
            self._stop.wait(self.interval)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()

    @property
    def peak_gb(self):
        return round((self.max_used - self.baseline) / 1024, 3)


def start_server(server_bin, model, port=8090, extra=()):
    """Start llama-server with the start_server.sh flags plus `--cache-ram 0`. Return the Popen (the caller stops it by PID)."""
    cmd = [server_bin, "-m", str(model), "--host", "127.0.0.1", "--port", str(port), *SERVER_FLAGS, *extra]
    log = open(os.environ.get("STARK_SERVER_LOG", os.devnull), "ab")
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def wait_health(url, proc=None, timeout=180):
    for _ in range(timeout):
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=1) as r:
                if json.loads(r.read()).get("status") == "ok":
                    return
        except Exception:
            pass
        time.sleep(1)
    raise RuntimeError("llama-server not healthy in time")


def stop_server(proc):
    """Stop the server we started, by PID only."""
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def make_engine(kind, url, direction=None, ct2_root="adapters/marian_ct2"):
    if kind == "llamacpp":
        from engines.llamacpp_engine import LlamaCppEngine

        eng = LlamaCppEngine(server_url=url, model_family="gemma4", strict_errors=True)
    elif kind == "marian-ct2":
        from engines.cuda_engine import MarianCT2Engine

        src, tgt = direction.split("-")
        eng = MarianCT2Engine(f"{ct2_root}/{direction}/active", source_lang=src, target_lang=tgt, device="cuda")
    else:
        raise ValueError(kind)
    eng.load()
    return eng


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", dest="sets", action="append", required=True)
    ap.add_argument("--out", dest="outs", action="append", required=True)
    ap.add_argument("--engine", choices=["llamacpp", "marian-ct2"], default="llamacpp")
    ap.add_argument("--server-url", default="http://127.0.0.1:8090")
    ap.add_argument("--model", help="GGUF path (sha256 in the meta file; the model to load with --serve)")
    ap.add_argument("--serve", action="store_true", help="start and stop llama-server here")
    ap.add_argument("--server-bin", help="llama-server binary (build is recorded)")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--prompt-variant", choices=glossary_prompt.VARIANTS, default="base")
    ap.add_argument("--smoke-terms", action="store_true", help="term files: only the smoke subset")
    ap.add_argument("--lang-pair", choices=["en-es", "es-en"])
    ap.add_argument(
        "--src-field",
        action="append",
        help="row field to translate (default src); FIELD for every set or PATH=FIELD for one --set; repeatable",
    )
    ap.add_argument("--ct2-root", default="/mnt/e/code/stark-translate/adapters/marian_ct2")
    ap.add_argument("--label", default="")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--release", action="store_true", help="allow a test set; the run is logged in the test ledger")
    ap.add_argument("--sha-cache", default=os.environ.get("STARK_BIG_TMP", "/tmp") + "/gguf_sha256.json")
    return ap


class GlossaryEngine:
    """Wrap a LlamaCppEngine: put the glossary block before the instruction. engines/ is not edited.

    Between the instruction and the text, E4B translated the block into its output (14 of 866 dev_v2 rows).

    The engine builds its prompt through `llamacpp_user_content`; during one call that name is swapped for a
    function that adds the block. Requests run one at a time, so the swap is safe.
    """

    def __init__(self, engine):
        self._engine = engine

    def __getattr__(self, name):
        return getattr(self._engine, name)

    def translate(self, text, *, source_lang="en", target_lang="es"):
        from engines import llamacpp_engine as le

        block = glossary_prompt.build_prompt_block(text, f"{source_lang}-{target_lang}")
        orig = le.llamacpp_user_content

        def with_block(t, **kw):
            return f"{block}\n\n{orig(t, **kw)}" if block else orig(t, **kw)

        le.llamacpp_user_content = with_block
        try:
            return self._engine.translate(text, source_lang=source_lang, target_lang=target_lang)
        finally:
            le.llamacpp_user_content = orig


def merge_meta(old, new):
    """Add one run's meta to an arm's meta.json. The top-level keys stay those of the first run; each set
    keeps the VRAM peak of the run that wrote it (a scripture run must not replace the sermon peak)."""
    out = dict(old)
    sets = out.setdefault("sets", {})
    for name, st in new.get("sets", {}).items():
        sets[name] = {**st, "vram_peak_gb": new.get("vram_peak_gb")}
    for k, v in new.items():
        if k != "sets":
            out.setdefault(k, v)
    return out


def wrap_prompt_variant(engine, variant):
    if variant not in glossary_prompt.VARIANTS:
        raise ValueError(f"prompt variant must be one of {glossary_prompt.VARIANTS}, not {variant!r}")
    if variant == "base":
        return engine
    if not hasattr(engine, "_model_family"):
        raise ValueError("the glossary variant needs the llamacpp engine")
    return GlossaryEngine(engine)


def main(argv=None):
    ap = build_parser()
    a = ap.parse_args(argv)
    if len(a.sets) != len(a.outs):
        ap.error("give one --out for each --set")
    test_ledger.enforce_generator(
        a.sets, release=a.release, tier="screen", system=a.label or a.model or a.engine, flag="--release"
    )
    meta = {
        "label": a.label,
        "prompt_variant": a.prompt_variant,
        "engine": a.engine,
        "model": a.model,
        "server_bin": a.server_bin,
        "src_field": {str(p): src_field_for(a.src_field, p) for p in a.sets},
    }
    if a.model:
        meta["model_sha256"] = sha256_file(a.model, a.sha_cache)
    if a.server_bin:
        meta["server_build"] = server_build(a.server_bin)
    proc = None
    url = a.server_url if not a.serve else f"http://127.0.0.1:{a.port}"
    try:
        sampler = VramSampler()
        with sampler:
            if a.serve:
                if not (a.server_bin and a.model):
                    ap.error("--serve needs --server-bin and --model")
                # the glossary block needs room: -c 512 of the base flags is too small
                extra = ("-c", "1024", "-np", "1") if a.prompt_variant == "glossary" else ()
                proc = start_server(a.server_bin, a.model, a.port, extra)
                meta["server_pid"] = proc.pid
                wait_health(url, proc)
            engines = {}
            meta["sets"] = {}
            for path, out in zip(a.sets, a.outs, strict=True):
                items = read_items(
                    path,
                    exclude_splits=() if a.release else ("test",),
                    only_smoke=a.smoke_terms and "terms" in path,
                    lang_pair=a.lang_pair,
                    src_field=src_field_for(a.src_field, path),
                )
                if a.limit:
                    items = items[: a.limit]
                key = "all" if a.engine == "llamacpp" else items[0]["lang_pair"]
                if key not in engines:
                    engines[key] = wrap_prompt_variant(
                        make_engine(a.engine, url, items[0]["lang_pair"], a.ct2_root), a.prompt_variant
                    )
                st = generate(engines[key], items, out)
                meta["sets"][Path(out).stem] = st
                print(f"{out}: {st}", flush=True)
            meta["vram_peak_gb"] = sampler.peak_gb
    finally:
        stop_server(proc)
    meta_path = Path(a.outs[0]).parent / "meta.json"
    old = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta_path.write_text(json.dumps(merge_meta(old, meta), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

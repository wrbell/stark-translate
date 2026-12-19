"""NVIDIA Riva-Translate-4B-Instruct-v2 screen adapter (screen only: not wired into any live path).

    python -m evals.mt_candidates.riva_translate --serve --server-bin $LLAMA/llama-server \
        --model riva-translate-4b-v2-Q4_K_M.gguf \
        --set $STARK_EVAL_DATA/mt_sermon_en_es/dev.jsonl --out arm/sermon_en_es.jsonl \
        --set $STARK_EVAL_DATA/mt_sermon_es_en/dev.jsonl --out arm/sermon_es_en.jsonl

The output format is the one of `evals.gen_mt`: JSONL {"id", "hyp", "latency_ms"} in the
`evals/schema.py` format, and a `meta.json` next to it (server build, model sha256, latency
percentiles, peak VRAM sampled with nvidia-smi). A rerun skips ids that are already done.

Runtime: llama.cpp GGUF (the production MT runtime), one request at a time, greedy decoding.
The prompt is the model card's chat template, built by `build_prompt` and sent as token ids
(`/tokenize` with special tokens parsed and no automatic BOS), so the server adds no second BOS.
Prompt styles:
  card    `chat_template.jinja` in the snapshot and the README (default). The language tag
          (en-es, es-en, en-es-us, es-us-en) picks the language names, and the user turn is
          "Translate this into <target>: <text>".
  legacy  the older template inside `tokenizer_config.json`: a system turn "You are an expert
          at translating text from <source> to <target>." and the raw text as the user turn.
`--es-variant es` is the card's European Spanish tag. `us` is the Latin American tag (-us).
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
from types import SimpleNamespace

from evals import glossary_prompt, test_ledger
from evals.gen_mt import merge_meta, src_field_for

SERVER_FLAGS = ["-ngl", "999", "-c", "1024", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0"]
WARMUP = (("Hello.", "en", "es"), ("The Lord is my shepherd.", "en", "es"), ("Dios es amor.", "es", "en"))
BOS_ID = 1
LANG_NAMES = {"es": "European Spanish", "us": "Latin American Spanish", "en": "English"}
STYLES = ("card", "legacy")


def lang_tag(source, target, es_variant="es"):
    """The card's language-pair tag, for example `en-es-us` or `es-en`."""
    if es_variant not in ("es", "us"):
        raise ValueError(f"es_variant must be 'es' or 'us', not {es_variant!r}")
    if (source, target) not in (("en", "es"), ("es", "en")):
        raise ValueError(f"unsupported pair {source}-{target}")
    es = "es" if es_variant == "es" else "es-us"
    return f"en-{es}" if source == "en" else f"{es}-en"


def build_prompt(text, source, target, es_variant="es", style="card", block=""):
    """Return the exact prompt string of the model card's chat template (generation prompt added)."""
    lang_tag(source, target, es_variant)  # validates the pair and the variant
    names = {"en": LANG_NAMES["en"], "es": LANG_NAMES[es_variant]}
    src_name, tgt_name = names[source], names[target]
    text = text.strip()
    note = f"{block}\n\n" if block else ""  # glossary variant only; empty keeps the card prompt as is
    if style == "card":
        return f"<s>System\n</s>\n<s>User\n{note}Translate this into {tgt_name}: {text}</s>\n<s>Assistant\n"
    if style == "legacy":
        system = f"You are an expert at translating text from {src_name} to {tgt_name}."
        return f"<s>System\n{system}</s>\n<s>User\n{note}{text}</s>\n<s>Assistant\n"
    raise ValueError(f"style must be one of {STYLES}, not {style!r}")


def _post(url, payload, timeout):
    req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


class RivaLlamaCppEngine:
    """Translate through a llama-server that holds the Riva-Translate GGUF."""

    def __init__(
        self,
        server_url="http://127.0.0.1:8090",
        es_variant="es",
        style="card",
        n_predict=384,
        timeout=120,
        prompt_variant="base",
    ):
        if prompt_variant not in glossary_prompt.VARIANTS:
            raise ValueError(f"prompt_variant must be one of {glossary_prompt.VARIANTS}, not {prompt_variant!r}")
        self.prompt_variant = prompt_variant
        self.url, self.es_variant, self.style = server_url.rstrip("/"), es_variant, style
        self.n_predict, self.timeout = n_predict, timeout
        build_prompt("x", "en", "es", es_variant, style)  # validate the options early

    def tokenize(self, prompt):
        return _post(f"{self.url}/tokenize", {"content": prompt, "add_special": False, "parse_special": True}, 30)[
            "tokens"
        ]

    def load(self):
        """Check that the prompt starts with exactly one BOS token and that `<s>` is one token."""
        ids = self.tokenize(build_prompt("Hello.", "en", "es", self.es_variant, self.style))
        if ids[:1] != [BOS_ID] or ids[1:2] == [BOS_ID]:
            raise RuntimeError(f"prompt must start with one BOS token (id {BOS_ID}); got {ids[:4]}")
        return self

    def translate(self, text, *, source_lang="en", target_lang="es"):
        block = ""
        if self.prompt_variant == "glossary":
            block = glossary_prompt.build_prompt_block(text, f"{source_lang}-{target_lang}")
        prompt = build_prompt(text, source_lang, target_lang, self.es_variant, self.style, block)
        t0 = time.perf_counter()
        body = {
            "prompt": self.tokenize(prompt),
            "n_predict": self.n_predict,
            "temperature": 0,
            "top_k": 1,
            "cache_prompt": False,
            "stop": ["</s>", "<s>"],
        }
        out = _post(f"{self.url}/completion", body, self.timeout)
        return SimpleNamespace(text=out.get("content", "").strip(), latency_ms=(time.perf_counter() - t0) * 1000)


# -- run helpers (same output format as evals.gen_mt) -------------------------------------


def read_items(path, exclude_splits=("test",), only_smoke=False, lang_pair=None, src_field="src"):
    """Read an Eval v2 set or a term file. Term rows of an excluded split (default: test) are dropped."""
    items = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            o = json.loads(line)
            if o.get("split") in exclude_splits or (only_smoke and not o.get("smoke")):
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


def percentile(values, q):
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * q / 100
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def generate(engine, items, out_path, warmup=True, now=time.perf_counter):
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
    with open(out_path, "a", encoding="utf-8") as fh:
        for it in items:
            if it["id"] in done:
                continue
            src, tgt = it["lang_pair"].split("-")
            t0 = now()
            try:
                hyp, err = engine.translate(it["src"], source_lang=src, target_lang=tgt).text or "", None
            except Exception as exc:  # a failed request is data: the metric sees an empty output
                hyp, err = "", str(exc)[:200]
            row = {"id": it["id"], "hyp": hyp, "latency_ms": round((now() - t0) * 1000, 2)}
            if err:
                row["error"] = err
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            done[it["id"]] = row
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


def sha256_file(path, cache_path=None):
    """sha256 of a file, cached by path, size and mtime (a GGUF is 3 to 8 GB)."""
    p = Path(path).resolve()
    st = p.stat()
    key = f"{p}|{st.st_size}|{int(st.st_mtime)}"
    cache = json.loads(Path(cache_path).read_text()) if cache_path and Path(cache_path).exists() else {}
    if key not in cache:
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for block in iter(lambda: fh.read(8 << 20), b""):
                h.update(block)
        cache[key] = h.hexdigest()
        if cache_path:
            Path(cache_path).write_text(json.dumps(cache, indent=1))
    return cache[key]


def server_build(server_bin):
    r = subprocess.run([server_bin, "--version"], capture_output=True, text=True, timeout=60)
    m = re.search(r"version:\s*(.+)", r.stdout + r.stderr)
    return m.group(1).strip() if m else "unknown"


def gpu_used_mib():
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True
    )
    return int(r.stdout.strip().splitlines()[0])


class VramSampler:
    """Sample total GPU memory with nvidia-smi in a thread. `peak_gb` is the peak above the idle baseline."""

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


def start_server(server_bin, model, port=8090):
    cmd = [server_bin, "-m", str(model), "--host", "127.0.0.1", "--port", str(port), *SERVER_FLAGS]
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


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", dest="sets", action="append", required=True)
    ap.add_argument("--out", dest="outs", action="append", required=True)
    ap.add_argument("--server-url", default="http://127.0.0.1:8090")
    ap.add_argument("--model", help="GGUF path (sha256 goes in the meta file; the model to load with --serve)")
    ap.add_argument("--serve", action="store_true", help="start and stop llama-server here")
    ap.add_argument("--server-bin", help="llama-server binary (build is recorded)")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--es-variant", choices=["es", "us"], default="es")
    ap.add_argument("--style", choices=STYLES, default="card")
    ap.add_argument("--prompt-variant", choices=glossary_prompt.VARIANTS, default="base")
    ap.add_argument("--smoke-terms", action="store_true", help="term files: only the smoke subset")
    ap.add_argument("--lang-pair", choices=["en-es", "es-en"])
    ap.add_argument(
        "--src-field",
        action="append",
        help="row field to translate (default src); FIELD for every set or PATH=FIELD for one --set; repeatable",
    )
    ap.add_argument("--release", action="store_true", help="allow a test set; the run is logged in the test ledger")
    ap.add_argument("--label", default="")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--sha-cache", default=os.environ.get("STARK_BIG_TMP", "/tmp") + "/gguf_sha256.json")
    return ap


def main(argv=None):
    ap = build_parser()
    a = ap.parse_args(argv)
    if len(a.sets) != len(a.outs):
        ap.error("give one --out for each --set")
    test_ledger.enforce_generator(
        a.sets, release=a.release, tier="screen", system=a.label or a.model or "riva-llamacpp", flag="--release"
    )
    meta = {"label": a.label, "engine": "riva-llamacpp", "model": a.model, "server_bin": a.server_bin}
    meta["src_field"] = {str(p): src_field_for(a.src_field, p) for p in a.sets}
    meta["prompt"] = {"style": a.style, "es_variant": a.es_variant, "decoding": "greedy", "variant": a.prompt_variant}
    if a.model:
        meta["model_sha256"] = sha256_file(a.model, a.sha_cache)
    if a.server_bin:
        meta["server_build"] = server_build(a.server_bin)
    proc = None
    url = f"http://127.0.0.1:{a.port}" if a.serve else a.server_url
    try:
        sampler = VramSampler()
        with sampler:
            if a.serve:
                if not (a.server_bin and a.model):
                    ap.error("--serve needs --server-bin and --model")
                proc = start_server(a.server_bin, a.model, a.port)
                meta["server_pid"] = proc.pid
                wait_health(url, proc)
            engine = RivaLlamaCppEngine(url, a.es_variant, a.style, prompt_variant=a.prompt_variant).load()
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
                st = generate(engine, items, out)
                meta["sets"][Path(out).stem] = st
                print(f"{out}: {st}", flush=True)
            meta["vram_peak_gb"] = sampler.peak_gb
    finally:
        stop_server(proc)
    meta_path = Path(a.outs[0]).parent / "meta.json"
    old = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta_path.write_text(json.dumps(merge_meta(old, meta), indent=2))  # a scripture run keeps the sermon peak
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

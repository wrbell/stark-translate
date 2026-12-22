#!/usr/bin/env python3
"""Plan and generate candidate translations for a future CPO preference set (data preparation, no claim).

Not an arm: no training and no score. The two LLM judges (hydrogen, neon) label chosen and rejected later.

How this differs from the closed `v2-cpo` arm (docs/latency_next_experiments.md; it lost to the control with both
judges). The v2-cpo triples came from tools/build_preference_triples.py: 4 samples at T=0.7 from the v1.1 model on
`sources_2k` (a Bible-verse pool), ranked by CometKiwi-XL QE (best = chosen, worst = rejected, margin filter). The v3
synthetic triples (sft_v3/cpo_triples_v3.jsonl) swapped one term or name by rule. Here instead:
  * candidates are on-policy: 1 greedy output and N samples from the current SFT model (v4a GGUF);
  * the sources are training-split sermon sentences, aimed at the classes the term suite flags (sacrament, James,
    covenant, book and person names, "other", scripture quotes), not a generic pool;
  * no QE metric picks the pair. Two LLM judges label it later, so a pair can also be "both good" or "both bad".

Sources: `sermon_pairs_train_v3` rows (the English side; all en2es, the pool has no Spanish source). A source is
dropped when it (1) trips evals.decontam on the guard splits (sermon id, exact or near text), or (2) shares words with
any term-suite item (templates included) or any dev/test MT segment (exact normalized match, or 4-gram overlap).

    python -m training.gen_cpo_candidates plan --out sources.jsonl          # CPU only
    STARK_LLAMA_BIN=<server binary> python -m training.gen_cpo_candidates generate \\
        --sources sources.jsonl --model m.gguf --out candidates.jsonl       # GPU: use scripts/cuda/gen_cpo_candidates.sh
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import sys
import time
import urllib.request
from pathlib import Path

from engines.translation_prompts import clean_translation, llamacpp_user_content
from evals import decontam, terms
from evals.gen_mt import server_build, sha256_file, start_server, stop_server, wait_health
from evals.splits import iter_jsonl

DATA = Path(os.environ.get("STARK_EVAL_DATA", "/mnt/e/data/eval_v2"))
POOL = "/mnt/e/data/sft_v3_dev2b/sermon_pairs_train_v3.jsonl"
GUARD_SPLITS = ("test", "dev", "mt_test", "mt_dev")  # as in training/configs/sft_v4a_mix.json
# Stratum order is also the priority when one sentence holds several flagged terms.
QUOTAS = {
    "sacrament": 400,
    "james": 400,
    "covenant": 300,
    "book": 400,
    "name": 300,
    "other": 500,
    "scripture_quote": 400,
}
SEED = 20261222
NGRAM = 4


def _words(text: str) -> list[str]:
    return decontam.normalize(text).split()


def _grams(text: str) -> set[str]:
    w = _words(text)
    return {" ".join(w[i : i + NGRAM]) for i in range(len(w) - NGRAM + 1)}


class Exclusion:
    """Exact normalized match or 4-gram overlap against the term suite and the MT dev/test segments."""

    def __init__(self, texts):
        self.exact, self.grams, self.sizes = set(), collections.defaultdict(list), []
        for t in texts:
            n = " ".join(_words(t))
            if not n:
                continue
            self.exact.add(n)
            g = _grams(t)
            self.sizes.append(len(g))
            for x in g:
                self.grams[x].append(len(self.sizes) - 1)

    def hit(self, text: str) -> bool:
        if " ".join(_words(text)) in self.exact:
            return True
        g = _grams(text)
        votes = collections.Counter(i for x in g for i in self.grams.get(x, ()))
        return any(v / len(g) >= 0.3 or v / self.sizes[i] >= 0.5 for i, v in votes.items())


def eval_texts(terms_path: Path, mt_dir: Path):
    """Every source text of the term file (all splits, synthetic templates too) and of every MT eval set file."""
    for row in iter_jsonl(terms_path):
        yield row["src"]
    for path in sorted(mt_dir.glob("mt_*/*.jsonl")):
        for row in iter_jsonl(path):
            for key in ("src", "prev"):
                if isinstance(row.get(key), str):
                    yield row[key]


def term_patterns(table: dict) -> list[tuple[str, str, re.Pattern]]:
    """(stratum, term, regex) from the term table; no term is invented here."""
    out = []
    for term, e in table["terms"].items():
        cls = e["cls"]
        if "(" in term and not term.startswith("James"):
            continue
        stratum = (
            "james" if term.startswith("James") else cls if cls in ("sacrament", "book", "name", "other") else None
        ) or ("covenant" if term == "covenant" else None)
        if stratum is None:
            continue
        flags = 0 if cls in ("book", "name") else re.IGNORECASE
        forms = {f for f in [*e.get("en_accepted", []), term] if "(" not in f}
        for f in forms:
            out.append((stratum, term, re.compile(rf"(?<!\w){re.escape(f)}(?:s|es)?(?!\w)", flags)))
    return out


def classify(text: str, tag_stratum: str | None, pats) -> tuple[str | None, list[str]]:
    hits = {}
    for stratum, term, rx in pats:
        if rx.search(text):
            hits.setdefault(stratum, set()).add(term)
    if tag_stratum == "scripture_quote":
        hits.setdefault("scripture_quote", set())
    for stratum in QUOTAS:
        if stratum in hits:
            return stratum, sorted({t for s in hits.values() for t in s})
    return None, []


def plan(pool, terms_path, mt_dir, table, quotas=QUOTAS, seed=SEED, leak=None):
    """Return (sources, report). `leak(row) -> bool` is the decontam check on one pool row."""
    excl, pats, rng = Exclusion(eval_texts(terms_path, mt_dir)), term_patterns(table), random.Random(seed)
    seen, by_stratum, rep = set(), collections.defaultdict(list), collections.Counter()
    for row in pool:
        text = (row.get("en") or "").strip()
        key = " ".join(_words(text))
        if not text or key in seen or row.get("direction", "en2es") != "en2es":
            continue
        seen.add(key)
        rep["pool"] += 1
        if leak and leak(row):
            rep["dropped_decontam"] += 1
        elif excl.hit(text):
            rep["dropped_eval_overlap"] += 1
        else:
            stratum, hit_terms = classify(text, row.get("stratum"), pats)
            if stratum:
                by_stratum[stratum].append(
                    {"id": row.get("segment_id") or key[:40], "src": text, "stratum": stratum, "terms": hit_terms}
                )
    sources = []
    for stratum, q in quotas.items():
        rows = sorted(by_stratum[stratum], key=lambda r: r["id"])
        rng.shuffle(rows)
        rep[f"available_{stratum}"], rep[f"taken_{stratum}"] = len(rows), min(q, len(rows))
        sources += rows[:q]
    return sources, dict(rep)


def decontam_leak_fn():
    registry, index, _ = decontam._context(GUARD_SPLITS, True, False)
    return lambda row: bool(decontam.scan_rows([row], registry, index, splits=GUARD_SPLITS).leaks)


def request(url, text, temperature, seed, timeout=60):
    payload = {
        "messages": [
            {
                "role": "user",
                "content": llamacpp_user_content(text, source_lang="en", target_lang="es", model_family="gemma4"),
            }
        ],
        "max_tokens": 256,
        "temperature": temperature,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if temperature > 0:
        payload["seed"] = seed
    req = urllib.request.Request(
        f"{url}/v1/chat/completions", json.dumps(payload).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:  # nosec B310
        msg = json.loads(r.read())["choices"][0]["message"]["content"]
    return clean_translation(msg.strip(), model_family="gemma4")


def candidate_row(src, greedy, samples, seed, meta):
    uniq = list(dict.fromkeys(s for s in samples if s))
    return {
        **{k: src[k] for k in ("id", "src", "stratum", "terms")},
        "greedy": greedy,
        "samples": uniq,
        "n_samples_requested": len(samples),
        "n_unique_samples": len(uniq),
        "n_samples_equal_greedy": sum(s == greedy for s in uniq),
        "seed": seed,
        **meta,
    }


def cmd_plan(a):
    table = terms.load_table()
    sources, rep = plan(
        iter_jsonl(Path(a.pool)), Path(a.terms), Path(a.mt_dir), table, seed=a.seed, leak=decontam_leak_fn()
    )
    print(json.dumps({"direction": "en2es", "total": len(sources), **rep}, indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "x", encoding="utf-8") as fh:
            fh.writelines(json.dumps(s, ensure_ascii=False) + "\n" for s in sources)
    return 0


def cmd_generate(a):
    server = os.environ.get("STARK_LLAMA_BIN")  # the path stays out of argv: the queue runner pgreps for the name
    if not server:
        sys.exit("set STARK_LLAMA_BIN to the server binary")
    src = [json.loads(x) for x in Path(a.sources).read_text(encoding="utf-8").splitlines() if x.strip()][: a.limit]
    out = Path(a.out)
    done = (
        {json.loads(x)["id"] for x in out.read_text().splitlines() if x.strip()} if a.resume and out.exists() else set()
    )
    if out.exists() and not a.resume:
        sys.exit(f"refusing to overwrite {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "model_sha256": sha256_file(a.model),
        "server_build": server_build(server),
        "temperature": a.temperature,
        "model": a.model,
        "sampler": "llama.cpp defaults (top_k 40, top_p 0.95) apart from temperature and seed",
    }
    proc, url, lat = None, f"http://127.0.0.1:{a.port}", []
    try:
        proc = start_server(server, a.model, a.port)
        wait_health(url, proc)
        request(url, "Hello.", 0.0, 0)  # warmup
        with open(out, "a", encoding="utf-8") as fh:
            for n, s in enumerate(src):
                if s["id"] in done:
                    continue
                t0 = time.perf_counter()
                seed = a.seed + 1000 * n
                greedy = request(url, s["src"], 0.0, 0)
                samples = [request(url, s["src"], a.temperature, seed + k) for k in range(1, a.samples + 1)]
                lat.append(time.perf_counter() - t0)
                fh.write(json.dumps(candidate_row(s, greedy, samples, seed, meta), ensure_ascii=False) + "\n")
                fh.flush()
    finally:
        stop_server(proc)
    if lat:
        lat.sort()
        meta.update(rows=len(lat), row_s_p50=lat[len(lat) // 2], row_s_max=lat[-1])
    Path(str(out) + ".meta.json").write_text(json.dumps(meta, indent=1))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--pool", default=POOL)
    p.add_argument("--terms", default=str(DATA / "terms/terms_v1.1.jsonl"))
    p.add_argument("--mt-dir", default=str(DATA))
    p.add_argument("--out")
    p.add_argument("--seed", type=int, default=SEED)
    p.set_defaults(fn=cmd_plan)
    g = sub.add_parser("generate")
    g.add_argument("--sources", required=True)
    g.add_argument("--model", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--samples", type=int, default=4)
    g.add_argument("--temperature", type=float, default=0.8)
    g.add_argument("--seed", type=int, default=SEED)
    g.add_argument("--limit", type=int)
    g.add_argument("--port", type=int, default=8095)
    g.add_argument("--resume", action="store_true")
    g.set_defaults(fn=cmd_generate)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())

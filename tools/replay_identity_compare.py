"""Compare two replay runs for an identity screen: ``replay_identity_compare.py <base_dir> <cand_dir>``.

Reads ``<dir>/metrics/ab_metrics_<session>_<lang>.csv``. Per language: rows, identical STT finals
(``english``), identical translations (``spanish_a``), e2e p95 (``e2e_latency_ms``; allowed growth is
max(5 %, 100 ms)) and the mean ``marian_similarity`` (allowed drop 2 pp). Exit 1 when finals or translations
differ or a check fails.

Default: rows pair by position, and a missing measurement is not checked. ``--strict`` (identity screens): rows
pair by ``(sample_start, sample_end)``; a range on one side only, a duplicate range, a row without a range, or a
missing e2e value fails; p95 and mean similarity use the matched rows. Previews must be measured: both sides need
a mean similarity, and the candidate may have at most max(1, 5 % of matched rows) fewer rows with a similarity value
than the base (main-vs-main runs differ by up to one row).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

LANGS = ("en", "es")


def load(directory: Path, session: str, lang: str) -> list[dict[str, str]]:
    with (directory / "metrics" / f"ab_metrics_{session}_{lang}.csv").open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _values(rows: list[dict[str, str]], key: str) -> list[float]:
    return [float(r[key]) for r in rows if r.get(key) not in ("", None)]


def p95(rows: list[dict[str, str]], key: str) -> float | None:
    vals = sorted(_values(rows, key))
    return vals[int(0.95 * (len(vals) - 1))] if vals else None


def mean(rows: list[dict[str, str]], key: str) -> float | None:
    vals = _values(rows, key)
    return sum(vals) / len(vals) if vals else None


def _by_range(rows: list[dict[str, str]]) -> dict[tuple[str, str], dict[str, str]] | None:
    """Rows keyed by sample range; None when a row has no range or a range repeats."""
    out: dict[tuple[str, str], dict[str, str]] = {}
    for r in rows:
        key = (r.get("sample_start") or "", r.get("sample_end") or "")
        if not all(key) or key in out:
            return None
        out[key] = r
    return out


def _measured(base: list[dict[str, str]], cand: list[dict[str, str]]) -> bool:
    """Every matched row has an e2e value on both sides. Similarity may be absent: a final with no preview
    has none, and whether a preview arrives in time varies between runs; the mean covers the rows that have it."""
    has = lambda r: r.get("e2e_latency_ms") not in ("", None)
    return all(has(x) and has(y) for x, y in zip(base, cand))


def compare_lang(base: list[dict[str, str]], cand: list[dict[str, str]], strict: bool = False) -> dict:
    n = max(len(base), len(cand))
    pairs = list(zip(base, cand))
    keyed_ok = True
    if strict:
        kb, kc = _by_range(base), _by_range(cand)
        keyed_ok = kb is not None and kc is not None
        if kb is not None and kc is not None:
            shared = [k for k in kb if k in kc]
            n = len(set(kb) | set(kc))
            pairs = [(kb[k], kc[k]) for k in shared]
            base, cand = [x for x, _ in pairs], [y for _, y in pairs]
        keyed_ok = keyed_ok and _measured(base, cand) and bool(pairs)
    stt = sum(x.get("english") == y.get("english") for x, y in pairs)
    tr = sum(x.get("spanish_a") == y.get("spanish_a") for x, y in pairs)
    pa, pb = p95(base, "e2e_latency_ms"), p95(cand, "e2e_latency_ms")
    ma, mb = mean(base, "marian_similarity"), mean(cand, "marian_similarity")
    latency_ok = pa is None or pb is None or pb - pa <= max(0.05 * pa, 100.0)
    sim_n = (len(_values(base, "marian_similarity")), len(_values(cand, "marian_similarity")))
    if strict:
        coverage_ok = sim_n[0] - sim_n[1] <= max(1, int(0.05 * len(pairs)))
        sim_ok = (
            ma is not None
            and mb is not None
            and coverage_ok
            and ma - mb <= 0.02 * (100.0 if max(ma, mb) > 1.0 else 1.0)
        )
    else:
        sim_ok = ma is None or mb is None or ma - mb <= 0.02 * (100.0 if max(ma, mb) > 1.0 else 1.0)
    return {
        "rows": (len(base), len(cand)),
        "stt": stt,
        "tr": tr,
        "n": n,
        "p95": (pa, pb),
        "sim": (ma, mb),
        "sim_n": sim_n,
        "ok": stt == tr == n and latency_ok and sim_ok and len(base) == len(cand) and keyed_ok,
        "latency_ok": latency_ok,
        "sim_ok": sim_ok,
    }


def _fmt(pair: tuple[float | None, float | None], spec: str) -> str:
    return " -> ".join("n/a" if v is None else format(v, spec) for v in pair)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("base_dir", type=Path)
    ap.add_argument("cand_dir", type=Path)
    ap.add_argument("--session", default="baseline_20261216")
    ap.add_argument("--strict", action="store_true", help="pair rows by sample range; missing values fail")
    args = ap.parse_args(argv)
    ok = True
    print("lang | rows | STT finals same | translations same | e2e p95 ms | marian sim | verdict")
    for lang in LANGS:
        r = compare_lang(
            load(args.base_dir, args.session, lang), load(args.cand_dir, args.session, lang), strict=args.strict
        )
        ok &= r["ok"]
        print(
            f"{lang} | {r['rows'][0]}/{r['rows'][1]} | {r['stt']}/{r['n']} | {r['tr']}/{r['n']} | "
            f"{_fmt(r['p95'], '.0f')} (ok={r['latency_ok']}) | {_fmt(r['sim'], '.3f')} (rows {r['sim_n'][0]}/{r['sim_n'][1]}, ok={r['sim_ok']}) | "
            f"{'PASS' if r['ok'] else 'FAIL'}"
        )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

"""Confidence bands of STT finals: how many finals sit at low stt_confidence, and are they speech or hallucination?

Pure CPU, no model. Inputs come from `python -m evals.run_stt_screen --candidate w16-ct2-live ...`:
the clips file (`stt_confidence`, `no_speech_prob`, `compression_ratio`, `audio_s`), the system file (`id`, `hyp`)
and the set file (the references). It reports, per band, the clip count and the WER, and for each candidate floor
F what the rule "conf <= F and words > 4" would drop, with and without the live `_should_suppress` filter.
It gives numbers only, no verdict.

    python tools/stt_conf_bands.py --clips X.clips.jsonl --system X.jsonl --set X.set.jsonl --out DIR
"""

from __future__ import annotations

import argparse
import ast
import json
import statistics
import sys
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# (label, low exclusive, high inclusive); the first band is conf == 0 exactly.
BANDS = (
    ("0.0", None, 0.0),
    ("(0,0.1]", 0.0, 0.1),
    ("(0.1,0.2]", 0.1, 0.2),
    ("(0.2,0.3]", 0.2, 0.3),
    ("(0.3,0.5]", 0.3, 0.5),
    ("(0.5,1.0]", 0.5, 1.0),
)
FLOORS = (0.0, 0.05, 0.1, 0.2)
MIN_WORDS = 4  # the rule drops "words > 4"
LIVE_PIPELINE = ROOT / "dry_run_ab.py"
_SUPPRESS_FUNCS = ("_should_suppress", "_normalize_suppress_text", "_phrase_matches")


def load_live_suppress(path: Path = LIVE_PIPELINE) -> Callable:
    """`_should_suppress` of the live pipeline, built from its source with ast (no heavy import, no stale copy)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in _SUPPRESS_FUNCS]
    if {f.name for f in funcs} != set(_SUPPRESS_FUNCS):
        raise ValueError(f"{path}: {_SUPPRESS_FUNCS} not all found")
    used = {n.id for f in funcs for n in ast.walk(f) if isinstance(n, ast.Name)}
    consts = []
    for n in tree.body:
        target = n.targets[0] if isinstance(n, ast.Assign) and len(n.targets) == 1 else getattr(n, "target", None)
        if isinstance(n, ast.Assign | ast.AnnAssign) and isinstance(target, ast.Name) and target.id in used:
            consts.append(n)
    module = ast.Module(body=[*consts, *funcs], type_ignores=[])
    ns: dict = {}
    # Runs only functions and constants taken from this repo's own dry_run_ab.py, never outside input.
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), ns)  # nosec B102
    return ns["_should_suppress"]


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def band_of(conf: float | None) -> str | None:
    if conf is None:
        return None
    for label, lo, hi in BANDS:
        if (lo is None and conf <= hi) or (lo is not None and lo < conf <= hi):
            return label
    return None


def build_records(clips, system, set_rows, normalizer, suppress) -> list[dict]:
    """One record per clip: conf, words, ref words, WER, and what the live filter does."""
    from evals.metrics_stt import segment_errors

    hyps = {r["id"]: r["hyp"] for r in system}
    refs = {}
    for r in set_rows:
        refs[r["id"]] = r["ref"] if "ref" in r else (r.get("refs") or [""])[0]
    out = []
    for c in clips:
        cid = c["id"]
        hyp, ref = hyps[cid], refs[cid]
        errs, ref_words = segment_errors(ref, hyp, normalizer)
        wer = errs / ref_words if ref_words else (0.0 if errs == 0 else 1.0)
        conf = c.get("stt_confidence")
        reason = suppress(
            hyp,
            conf,
            c.get("audio_s"),
            no_speech_prob=c.get("no_speech_prob"),
            compression_ratio=c.get("compression_ratio"),
        )
        out.append(
            {
                "id": cid,
                "conf": conf,
                "band": band_of(conf),
                "hyp_words": len(hyp.split()),
                "ref_words": ref_words,
                "errors": errs,
                "wer": wer,
                "live_suppressed": reason is not None,
                "live_reason": reason,
            }
        )
    return out


def _stats(values: list[float]) -> dict:
    if not values:
        return {"mean": None, "median": None, "max": None}
    return {"mean": statistics.fmean(values), "median": statistics.median(values), "max": max(values)}


def band_report(recs: list[dict]) -> list[dict]:
    rows = []
    for label, _, _ in BANDS:
        b = [r for r in recs if r["band"] == label]
        ref_w = sum(r["ref_words"] for r in b)
        rows.append(
            {
                "band": label,
                "n": len(b),
                "hyp_words": _stats([r["hyp_words"] for r in b]),
                "n_hyp_words_gt4": sum(1 for r in b if r["hyp_words"] > MIN_WORDS),
                "wer_corpus": sum(r["errors"] for r in b) / ref_w if ref_w else None,
                "wer_clip": _stats([r["wer"] for r in b]),
                "n_wer_ge_1": sum(1 for r in b if r["wer"] >= 1.0),
                "n_live_suppressed": sum(1 for r in b if r["live_suppressed"]),
            }
        )
    return rows


def floor_report(recs: list[dict], floors=FLOORS) -> list[dict]:
    rows = []
    for f in floors:
        dropped = [r for r in recs if r["conf"] is not None and r["conf"] <= f and r["hyp_words"] > MIN_WORDS]
        extra = [r for r in dropped if not r["live_suppressed"]]

        def agg(rs: list[dict]) -> dict:
            return {
                "n": len(rs),
                "ref_words_lost": sum(r["ref_words"] for r in rs),
                "n_wer_ge_1": sum(1 for r in rs if r["wer"] >= 1.0),
                "hyp_words_of_wer_ge_1": sum(r["hyp_words"] for r in rs if r["wer"] >= 1.0),
                "n_wer_le_0.2": sum(1 for r in rs if r["wer"] <= 0.2),
            }

        rows.append({"floor": f, "all_dropped": agg(dropped), "not_already_suppressed": agg(extra)})
    return rows


def live_report(recs: list[dict]) -> dict:
    reasons: dict[str, int] = {}
    for r in recs:
        if r["live_suppressed"]:
            key = (r["live_reason"] or "").split(" (")[0].split("=")[0].strip()
            reasons[key] = reasons.get(key, 0) + 1
    return {"n_suppressed": sum(r["live_suppressed"] for r in recs), "by_reason": dict(sorted(reasons.items()))}


def make_report(clips, system, set_rows, normalizer, suppress) -> dict:
    recs = build_records(clips, system, set_rows, normalizer, suppress)
    return {
        "n_clips": len(recs),
        "n_without_confidence": sum(1 for r in recs if r["conf"] is None),
        "bands": band_report(recs),
        "floors": floor_report(recs),
        "live_filter": live_report(recs),
        "rule": f"drop when conf <= F and hyp words > {MIN_WORDS}",
    }


def _fmt(x) -> str:
    return "-" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))


def render_md(rep: dict) -> str:
    L = [
        "# STT confidence bands",
        "",
        f"Clips: {rep['n_clips']} (without confidence: {rep['n_without_confidence']}). Rule: {rep['rule']}.",
        "",
        "## Bands",
        "",
        "| band | n | hyp words mean | n words>4 | WER corpus | WER clip median | n WER>=1 | n live-suppressed |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for b in rep["bands"]:
        L.append(
            f"| {b['band']} | {b['n']} | {_fmt(b['hyp_words']['mean'])} | {b['n_hyp_words_gt4']} "
            f"| {_fmt(b['wer_corpus'])} | {_fmt(b['wer_clip']['median'])} | {b['n_wer_ge_1']} "
            f"| {b['n_live_suppressed']} |"
        )
    L += [
        "",
        "## Floors",
        "",
        "| F | scope | n dropped | ref words lost | n WER>=1 | hyp words of WER>=1 | n WER<=0.2 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rep["floors"]:
        for scope, key in (("all", "all_dropped"), ("not already suppressed", "not_already_suppressed")):
            a = r[key]
            L.append(
                f"| {r['floor']} | {scope} | {a['n']} | {a['ref_words_lost']} | {a['n_wer_ge_1']} "
                f"| {a['hyp_words_of_wer_ge_1']} | {a['n_wer_le_0.2']} |"
            )
    lf = rep["live_filter"]
    L += ["", "## Live filter (`_should_suppress`)", "", f"Suppressed: {lf['n_suppressed']}.", ""]
    L += [f"- {k}: {v}" for k, v in lf["by_reason"].items()]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--system", required=True)
    ap.add_argument("--set", required=True, help="the .set.jsonl of the run (references)")
    ap.add_argument("--out", required=True, help="folder for report.json and report.md")
    ap.add_argument("--lang", default="en")
    args = ap.parse_args(argv)
    from evals.metrics_stt import get_normalizer

    rep = make_report(
        read_jsonl(args.clips),
        read_jsonl(args.system),
        read_jsonl(args.set),
        get_normalizer(args.lang),
        load_live_suppress(),
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "report.md").write_text(render_md(rep), encoding="utf-8")
    print(f"{rep['n_clips']} clips -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

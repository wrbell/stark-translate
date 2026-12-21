"""Eval v2 runner.

    python -m evals.run --tier smoke --set data.jsonl --system sys.jsonl \
        --control ctl.jsonl --out out_dir [--task mt|stt] [--device cuda]
        [--term-results terms.json] [--judge-verdict judge.json]
        [--terms-system t_sys.jsonl --terms-control t_ctl.jsonl [--terms-items items.jsonl] [--terms-judge]]

Writes report.json and report.md. The default gate follows DESIGN.md "Automatic default gate"
(`evals/gate.py`): one-sided non-inferiority guardrails (no Holm), then a promotion claim.
Verdicts: fail, incomplete, no-promotion (guardrails hold, no claim), pass. Inputs:
  1. MetricX and XCOMET bounds from the paired bootstrap. chrF++, BLEU, COMET-22, CometKiwi
     and WER are report-only;
  2. term accuracy per class and the ambiguity set (`--term-results`: {class: {"lower_bound_1s": float,
     "n": int}}; the old {"regression": bool} form still works). `--terms-system` and
     `--terms-control` compute this input with `evals.terms`; the guardrail is lower bound >= -2 pp;
  3. the judge verdict (`--judge-verdict`: {"verdict": "pass"|"fail"|...}).
A missing input that the tier requires gives "incomplete", never "pass".
A judge verdict counts only when it names its judges (`"judges": [...]`) and every
named judge has a passing latest calibration (`evals/judge_calibration.py`);
otherwise it is a missing input. `--run-judges` runs the tier judge (screen:
pairwise, release: pairwise and MQM; at release give `--judge-verdict` twice) and fills this slot. By default the judge load is split between the
Gemini family (hydrogen, neon-high) and the terra family (`--judge-split gemini,terra`): each
segment goes to one family by a hash of its id and `--judge-overlap` (0.2) of the segments go to
both. The verdict is `incomplete` when a family is uncalibrated or the families disagree on the
overlap.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from evals import (
    gate,
    judge_calibration,
    judge_common,
    judge_mqm,
    judge_pairwise,
    metrics_mt,
    metrics_stt,
    schema,
    stats,
    test_ledger,
    tiers,
)
from evals.gate import TERM_MARGIN
from evals.tiers import TIERS

ALPHA = 0.05


class CorpusScores(list):
    """Per-clip WER values that also carry (errors, reference words) per clip.

    The gate reports corpus WER (sum of errors / sum of reference words), not the per-clip mean.
    """

    errors: list[int]
    words: list[int]


def _stt_scores(name, segs, hyps, normalizer):
    refs = [s.refs[0] for s in segs]
    norm = normalizer if name == "wer" else None
    out = CorpusScores(metrics_stt.per_segment_wer(refs, hyps, norm))
    pairs = [metrics_stt.segment_errors(r, h, norm) for r, h in zip(refs, hyps, strict=True)]
    out.errors, out.words = [e for e, _ in pairs], [w for _, w in pairs]
    return out


def _corpus(sv, idx):
    return sum(sv.errors[i] for i in idx) / max(1, sum(sv.words[i] for i in idx))


def score_all(task, metric_names, pairing, device="cpu", scorers=None, normalizer=None):
    """Return {metric: (values, higher_is_better)}. `scorers` injects fakes in tests."""
    segs, hyps = pairing.segments, pairing.hyps
    out = {}
    for name in metric_names:
        if task == "stt":
            if name == "wer" and normalizer is None:
                normalizer = metrics_stt.get_normalizer(segs[0].lang_pair.split("-")[0])
            out[name] = (_stt_scores(name, segs, hyps, normalizer), False)
        else:
            injected = (scorers or {}).get(name)
            sc = injected or metrics_mt.build_scorer(name, device)
            try:
                vals = sc.score([s.src for s in segs], hyps, [list(s.refs) for s in segs])
            finally:
                if injected is None:
                    sc.close()  # free a 14 GB XL checkpoint before the next metric loads
            out[name] = (vals, sc.higher_is_better)
    return out


def stt_term_results(segs, ps, pc, resamples, table=None, margin=TERM_MARGIN, seed=0, allow_stem=False):
    """Glossary-term recall of system and control, per clip, for the STT gate (`gate_verdict` term input).

    Clip recall = hits / reference terms, over the clips whose reference holds a tier2 term (the same clips
    for both systems). Delta = system - control, paired by clip, bootstrap clustered by sermon (like WER).
    Returns {"all": ..., <class>: ...}. `regression` is true when the one-sided 95 % lower bound of the delta
    (`lower_bound_1s`, the DESIGN guardrail: no Holm) is below -`margin`. Spanish clips need spaCy
    (RuntimeError otherwise) unless `allow_stem` (tests only: the stemmer is not a gate input).
    """
    from evals import stats, terms

    if not allow_stem and any(s.lang_pair.startswith("es") for s in segs) and not terms.spacy_available():
        # the fallback stemmer is not a gate input (#279): Spanish clips need spaCy es_core_news_md
        raise RuntimeError("spaCy es_core_news_md is not installed; Spanish STT term recall needs it")
    table = table or terms.load_table()
    per_class: dict[str, list[tuple[float, float, str | None]]] = defaultdict(list)
    for s, hs, hc in zip(segs, ps.hyps, pc.hyps, strict=True):
        lang = s.lang_pair.split("-")[0]
        a = metrics_stt.clip_term_hits(s.refs[0], hs, lang, table)
        b = metrics_stt.clip_term_hits(s.refs[0], hc, lang, table)
        total = [sum(v[0] for v in a.values()), sum(v[1] for v in a.values()), sum(v[1] for v in b.values())]
        for cls, (exp, hit) in a.items():
            per_class[cls].append((hit / exp, b[cls][1] / exp, s.group))
        if total[0]:
            per_class["all"].append((total[1] / total[0], total[2] / total[0], s.group))
    out = {}
    for cls, rows in sorted(per_class.items()):
        sv, cv = [r[0] for r in rows], [r[1] for r in rows]
        groups = [r[2] for r in rows] if all(r[2] for r in rows) else None
        bs = stats.paired_bootstrap(sv, cv, resamples, seed, groups=groups).as_dict()
        # one-sided non-inferiority at alpha 0.05 = the 5th percentile = the lower end of a 90 % interval
        lower = stats.paired_bootstrap(sv, cv, resamples, seed, groups=groups, alpha=0.10).ci_low
        out[cls] = {
            "n_clips": len(rows),
            "system_recall": sum(sv) / len(sv),
            "control_recall": sum(cv) / len(cv),
            **bs,
            "lower_bound_1s": lower,
            "margin": -margin,
            "regression": bool(lower < -margin),
        }
    # Holm over the one-sided p of a gain (a loss is p 1 and takes no rank): the rule of gate.term_claim_p.
    # It is for the promotion claim only, never the guardrail.
    adj = stats.holm([gate.one_sided_p(out[c]) for c in out])
    for c, p_adj in zip(out, adj, strict=True):
        out[c]["improvement"] = bool(out[c]["delta"] > 0 and p_adj < ALPHA)
    return out


def _boot(sv, cv, a, b, idx, groups, resamples, seed, alpha=ALPHA):
    """Paired bootstrap over `idx`: corpus WER for STT scores, mean of `a - b` otherwise."""
    if hasattr(sv, "errors") and hasattr(cv, "errors"):  # control first: delta = control - system
        num_c, num_s = [cv.errors[i] for i in idx], [sv.errors[i] for i in idx]
        return stats.paired_ratio_bootstrap(num_c, num_s, [sv.words[i] for i in idx], resamples, seed, groups, alpha)
    return stats.paired_bootstrap([a[i] for i in idx], [b[i] for i in idx], resamples, seed, groups, alpha)


def compare(task, metric_names, segs, sys_scores, ctl_scores, resamples, seed=0):
    """Paired bootstrap per metric, overall and per stratum. Deltas are 'improvement positive'."""
    groups = [s.group for s in segs] if all(s.group for s in segs) else None
    results = {}
    for name in metric_names:
        sv, hib = sys_scores[name]
        cv, _ = ctl_scores[name]
        sign = 1.0 if hib else -1.0
        a = [sign * x for x in sv]
        b = [sign * x for x in cv]
        corpus = hasattr(sv, "errors") and hasattr(cv, "errors")

        everyone = list(range(len(segs)))
        overall = _boot(sv, cv, a, b, everyone, groups, resamples, seed).as_dict()
        strata = {}
        by = defaultdict(list)
        for i, s in enumerate(segs):
            by[s.stratum].append(i)
        for st, idx in sorted(by.items()):
            g = [groups[i] for i in idx] if groups else None
            strata[st] = _boot(sv, cv, a, b, idx, g, resamples, seed).as_dict()
            strata[st]["system_mean"] = _corpus(sv, idx) if corpus else sum(sv[i] for i in idx) / len(idx)
            strata[st]["control_mean"] = _corpus(cv, idx) if corpus else sum(cv[i] for i in idx) / len(idx)
        # one-sided alpha 0.05 = the 5th percentile = the low end of a 90 % interval (no Holm)
        overall["lower_1s"] = _boot(sv, cv, a, b, everyone, groups, resamples, seed, 0.10).ci_low
        overall["system_mean"] = _corpus(sv, everyone) if corpus else sum(sv) / len(sv)
        overall["control_mean"] = _corpus(cv, everyone) if corpus else sum(cv) / len(cv)
        overall["higher_is_better"] = hib
        results[name] = {"overall": overall, "strata": strata}
    adj = stats.holm([results[m]["overall"]["p_value"] for m in metric_names])
    for m, p in zip(metric_names, adj, strict=True):
        results[m]["overall"]["p_holm"] = p
    return results


def stt_summary_side(f):
    """Gate measurement from an STT screen `<tag>.summary.json`, or None when the file is missing.

    peak_mem_mb is a VRAM delta (peak minus the idle baseline before the model load, in MiB), as the
    MT side does. It is `latency_b1.vram.delta_mib` (batch-1 footprint, as the CT2 control decodes)
    only when that block has `batch1_valid` true (pre-load baseline, >= 10 samples). Older summaries
    lack the flag: their batch-1 sampler started after the load (baseline 0 on 4 of 5 runs of
    2026-12-18, Carbon review 14:58, finding 2), so they fall back to the whole-run `vram.delta_mib`. A block with the flag false (too few samples)
    gives no peak_mem_mb: the gate then reports the input as missing (verdict `incomplete`).
    A schema-5 summary also has `vram.load` (the load window, same baseline); when the batch-1 block is
    valid, peak_mem_mb is the larger of the load delta and the batch-1 delta. Without `vram.load` it is
    the batch-1 delta alone.
    latency_p95_ms is the batch-1 p95: the batch-8 quality-pass p95 is "not comparable between
    candidates" (its own note), so it is only the fallback for old summaries. A summary with
    `vram_schema` but no `latency_b1` (a run with --latency-n 0) gives neither value: the gate reports
    them as missing (Carbon review 2057, finding 1).
    """
    if not Path(f).exists():
        return None
    d = json.loads(Path(f).read_text())
    b1 = d.get("latency_b1") or {}
    if d.get("vram_schema") is not None and not b1:  # a run with --latency-n 0: batch-8 numbers only, never gated
        return {}
    vram = d.get("vram") or {}
    lat = (b1.get("latency_ms") or {}).get("p95") or (d.get("quality_pass_batch_latency_ms") or {}).get("p95")
    b1_vram = b1.get("vram") or {}
    if "batch1_valid" not in b1_vram:  # an old summary has no validity flag: the whole-run delta is all there is
        mem = vram.get("delta_mib")
    else:  # a flagged but invalid block gives no memory: never compare batch 8 with the control's batch 1
        mem = b1_vram.get("delta_mib") if b1_vram["batch1_valid"] is True else None
        load = vram.get("load") or {}  # schema 5: the load window can need more than batch 1 does
        if mem is not None and load.get("delta_mib") is not None:
            mem = max(mem, load["delta_mib"])
    vals = {"latency_p95_ms": lat, "peak_mem_mb": mem}
    out = {k: v for k, v in vals.items() if v is not None}
    if out and b1.get("n") is not None:  # the batch-1 sample: `latency_sample(rows, n, seed)` in run_stt_screen
        out["sample"] = {
            "n": b1["n"],
            "seed": b1.get("seed"),
            "set": d.get("set"),
            "clip_ids_sha256": b1.get("clip_ids_sha256"),  # absent in older summaries: never paired
        }
    return out


def latency_from_meta(
    system_dir, control_dir, set_name, control_set_name=None, system_summary=None, control_summary=None
):
    """`latency` input of the gate from the arms' meta.json files, or None when either is missing.

    Reads `sets[set_name].latency_ms_p95` and `sets[set_name].vram_peak_gb`; the top-level
    `vram_peak_gb` is the fallback. VRAM is in GB there and in MB (x 1024) in the gate.

    An STT screen writes no meta.json. It writes `<tag>.summary.json` (see `stt_summary_side`);
    the tag differs per side, so `control_set_name` names the control's (default: `set_name`).

    `system_summary` and `control_summary` (STT only) name the `<tag>.summary.json` to read for that
    side, in place of the meta.json or summary beside the outputs.
    """

    schemas = []  # vram_schema of each side that came from an STT summary

    def summary(f):
        if Path(f).exists():
            schemas.append(json.loads(Path(f).read_text()).get("vram_schema"))
        return stt_summary_side(f)

    def side(arm_dir, name, override=None):
        if override:
            return summary(override)
        f = Path(arm_dir) / "meta.json"
        if not f.exists():
            return summary(Path(arm_dir) / f"{name}.summary.json")
        meta = json.loads(f.read_text())
        st = (meta.get("sets") or {}).get(set_name) or {}
        gb = st.get("vram_peak_gb", meta.get("vram_peak_gb"))
        vals = {"latency_p95_ms": st.get("latency_ms_p95"), "peak_mem_mb": gb * 1024 if gb is not None else None}
        return {k: v for k, v in vals.items() if v is not None}

    s = side(system_dir, set_name, system_summary)
    c = side(control_dir, control_set_name or set_name, control_summary)
    if s is None or c is None:
        return None
    out = {"system": s, "control": c}
    if schemas:  # STT summaries: p95 is paired only when both sides timed the same batch-1 sample
        ss, cs = s.pop("sample", None), c.pop("sample", None)
        out["paired"] = (
            ss is not None and ss == cs and ss.get("seed") is not None and ss.get("clip_ids_sha256") is not None
        )
        if not out["paired"]:
            out["pair_note"] = (
                f"latency samples differ, or the clip list (clip_ids_sha256) is not recorded: system {ss}, control {cs}"
            )
    if len(schemas) == 2 and schemas[0] != schemas[1]:
        # peak_mem_mb differs in meaning across vram_schema (5 adds the load window): do not compare it
        s.pop("peak_mem_mb", None)
        c.pop("peak_mem_mb", None)
        out["memory_note"] = f"vram_schema {schemas[0]} vs {schemas[1]}: memory not compared"
    return out


def judge_pair_gap(judges):
    """Why a verdict cannot gate a default (it needs hydrogen AND a neon variant), or None."""
    names = [str(j) for j in judges]
    lack = []
    if "hydrogen" not in names:
        lack.append("hydrogen")
    if not any(j.startswith("neon") for j in names):
        lack.append("neon")
    return f"verdict lacks the required judge pair: no {' and no '.join(lack)} (has {names})" if lack else None


def _has_result(s, mode):
    """True when a judge summary holds the number the gate reads: pairwise win rate and bound, or MQM delta.upper."""
    if not isinstance(s, dict):
        return False
    pair = isinstance(s.get("win_rate"), (int, float)) and gate.pairwise_bound(s) is not None
    mqm = isinstance((s.get("delta") or {}).get("upper") if isinstance(s.get("delta"), dict) else None, (int, float))
    return pair if mode == "pairwise" else mqm if mode == "mqm" else pair or mqm


def _result_names(j, mode):
    """Judge name -> has a usable summary (flat report, or family -> judge when split)."""
    have = {}
    for k, v in ((j.get("report") or {}).get("judges") or {}).items():
        if isinstance(v, dict) and not _has_result(v, None) and any(isinstance(x, dict) for x in v.values()):
            have |= {n: _has_result(s, mode) for n, s in v.items()}
        else:
            have[k] = _has_result(v, mode)
    return have


def _counted(names):
    """The judges the gate counts: hydrogen and the neon variants."""
    return {n for n in names if n == "hydrogen" or n.startswith("neon")}


def judge_result_gap(j, mode):
    """Why a verdict's report has no usable hydrogen and neon results, or None. Names alone do not count."""
    have = _result_names(j, mode)
    lack = [w for w, ok in (("hydrogen", lambda n: n == "hydrogen"), ("neon", lambda n: n.startswith("neon")))
            if not any(h and ok(n) for n, h in have.items())]  # fmt: skip
    label = mode or "judge"
    return "; ".join(f"no result for {w} ({label}) in the verdict report" for w in lack) or None


HASH_KEYS = ("candidate_sha256", "control_sha256", "set_sha256")


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if path and Path(path).is_file() else None


def _input_ids(a):
    """sha256 of the candidate output, control output and segment set files, for the verdict `inputs`."""
    return {"candidate_sha256": _sha256(a.system), "control_sha256": _sha256(a.control), "set_sha256": _sha256(a.data)}


def judge_inputs(ids):
    """The input hashes of a run (from `ids`), or None when it knows none."""
    got = {k: (ids or {}).get(k) for k in HASH_KEYS}
    return got if any(got.values()) else None


def _hash_gap(j, ids, required):
    """Why the verdict's `inputs` do not match the hashes of this run, or None."""
    known = judge_inputs(ids)
    if known is None and not required:
        return None
    have = j.get("inputs") if isinstance(j.get("inputs"), dict) else {}
    miss = [k for k in HASH_KEYS if (known is None or known.get(k)) and not have.get(k)]
    if miss:
        return f"verdict inputs lack {', '.join(miss)} (an old verdict, or one made without hashes)"
    bad = [k for k in HASH_KEYS if known and known.get(k) and have.get(k) != known[k]]
    return f"verdict inputs differ from this run: {', '.join(bad)}" if bad else None


def _tier_modes(tier_cfg):
    """The verdict modes the tier needs: `judge_modes`, else the single `judge_mode`."""
    return list(tier_cfg.get("judge_modes") or ([tier_cfg["judge_mode"]] if tier_cfg.get("judge_mode") else []))


def _judge_check(j, calibration_path, ids, modes, require_hashes=False, required=True, tier_cfg=None, n_set=None):
    """("fail"|"incomplete"|"ok", message) for one judge verdict."""
    v = str(j.get("verdict", "")).lower()
    if v == "fail":
        return "fail", f"judge verdict fail ({j.get('mode') or 'unknown mode'})"
    if v == "incomplete":
        return "incomplete", "judge (incomplete: " + "; ".join(j.get("report", {}).get("reasons", [])) + ")"
    if v != "pass":  # only an explicit pass can support promotion
        return "incomplete", f"judge (verdict {j.get('verdict')!r} is not 'pass'; {j.get('mode') or 'unknown mode'})"
    if gap := judge_pair_gap(j.get("judges", [])):
        # No human gate exists: AGENTS.md needs the Gemini hydrogen and neon judges. Terra may add to them.
        return "incomplete", "judge (" + gap + ")"
    if not modes and required:
        return "incomplete", "judge (the tier declares no judge mode, so no verdict can match it)"
    if modes and j.get("mode") not in modes:
        return "incomplete", f"judge (mode {j.get('mode')!r} is not one of {modes})"
    if gap := judge_result_gap(j, j.get("mode")):
        return "incomplete", "judge (" + gap + ")"
    scored = [n for n, ok in _result_names(j, j.get("mode")).items() if ok]
    declared, got = _counted(map(str, j.get("judges", []))), _counted(scored)
    if declared != got:
        return "incomplete", f"judge (declared {sorted(declared)} but results are for {sorted(got)})"
    if problems := judge_calibration.check_judges(sorted(scored), calibration_path or judge_calibration.DEFAULT_PATH):
        return "incomplete", "judge (not calibrated: " + "; ".join(problems) + ")"
    for k in ("system", "control"):  # verdicts from run_judges name them; a bare file may not
        if j.get(k) and ids and ids.get(k) and Path(str(j[k])).stem != Path(str(ids[k])).stem:
            return "incomplete", f"judge ({j.get('mode')} verdict was made for {k} {j[k]}, not {ids[k]})"
    if gap := _hash_gap(j, ids, require_hashes):
        return "incomplete", "judge (" + gap + ")"
    need = _judge_need(tier_cfg, j.get("mode"), j, n_set) if tier_cfg and required else None
    if need and (gap := _count_gap(j, scored, need)):
        return "incomplete", f"judge ({j.get('mode')} verdict: {gap})"
    return "ok", ""


def _count_gap(j, scored, need):
    """Why the verdict's segment counts miss the tier need, or None.

    The gate does not trust the counts a verdict states. It recomputes the judged counts from `j["report"]`
    (`_scored_counts`) and the assigned counts from `j["ids"]` (`_judge_counts`), and the stated values must
    equal them. Non-split: hydrogen and the neon variant each scored `need` segments. Split (Willem's
    decision: the Gemini and terra families share the segments): the union of judged segments reaches
    `need`, and hydrogen and neon each scored every segment assigned to their family (above 0).
    """
    stated = j.get("n_by_judge")
    if not isinstance(stated, dict):
        return "it does not say how many segments each judge scored"
    rep = j.get("report") if isinstance(j.get("report"), dict) else {}
    int_ = lambda d, k: d.get(k) if isinstance(d, dict) and type(d.get(k)) is int else None
    names = sorted(_counted(scored))
    if not j.get("split"):
        for name in names:
            row = (rep.get("judges") or {}).get(name)
            n = int_(row, "n") if int_(row, "n") is not None else int_(rep, "n")  # MQM keeps one `n` for both judges
            if n is None:
                return f"the report has no judged count for {name}"
            if int_(stated, name) != n:
                return f"{name}: the verdict says {stated.get(name)} judged, its report shows {n}"
            if n < need:
                return f"{name} scored {n} segments; the tier needs {need}"
        return None
    try:
        fams = _split_families(j["split"])
    except (ValueError, TypeError):
        return "the verdict names an unknown judge family"
    by, union = _scored_counts(rep, fams)
    if union is None:
        return "the report does not give the union of segments judged"
    if int_(j, "n_segments") != union:
        return f"the verdict says {j.get('n_segments')} segments judged in all, its report shows {union}"
    if union < need:
        return f"the families judged {union} segments in all; the tier needs {need}"
    ids, overlap = j.get("ids"), rep.get("overlap", j.get("overlap"))
    if not isinstance(ids, list) or not ids or isinstance(overlap, bool) or not isinstance(overlap, (int, float)):
        return "the verdict lacks the ids or the overlap needed to recount the segments assigned to each judge"
    assigned = _judge_counts([str(i) for i in ids], fams, overlap)
    for name in names:
        n, want = by.get(name), assigned.get(name)
        if n is None:
            return f"the report has no judged count for {name}"
        if int_(stated, name) != n:
            return f"{name}: the verdict says {stated.get(name)} judged, its report shows {n}"
        if int_(j.get("n_assigned_by_judge"), name) != want:
            return f"{name}: the verdict's assigned count differs from the recount ({want})"
        if not want or n != want:
            return f"{name} scored {n} of {want} segments assigned to its family; it must score all, and at least one"
    return None


def _term_gap(term_results, tier_cfg, task, items_sha=None, hyp_sha=None):
    """Why the term report cannot back the gate, or None. `_meta` comes from `terms.run_terms`."""
    rows = {k: v for k, v in term_results.items() if k != "_meta"}
    if not rows:
        return "the term report has no class results"
    if task == "stt":  # STT recall comes from the glossary table, not an items file
        return None
    subset = tier_cfg.get("term_subset", "full")
    meta = term_results.get("_meta")
    if not isinstance(meta, dict):
        return "the term report does not say which subset and classes it covers (an old report); re-score it"
    if meta.get("subset") != subset:
        return f"the term report scored the {meta.get('subset')!r} subset; the tier needs {subset!r}"
    n = meta.get("n_items")
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        return "the term report scored no items"
    expected = meta.get("expected_classes")
    if not isinstance(expected, list) or not expected:
        return "the term report names no expected classes"
    if miss := sorted(set(map(str, expected)) - set(rows)):
        return f"the term report lacks the classes {miss}"
    want = term_exclude_splits(tier_cfg)
    if meta.get("excluded_splits") != sorted(want):
        return f"term report leaves out splits {meta.get('excluded_splits')}; the tier leaves out {sorted(want)}"
    from evals import terms

    if meta.get("lemmatizer") != terms.SPACY_LEMMATIZER:  # the stemmer fallback is not a gate input (#279)
        return f"the term report was scored with lemmatizer {meta.get('lemmatizer')!r}, not {terms.SPACY_LEMMATIZER!r}"
    # Term evidence counts at every tier only when bound to this run's items and hypothesis files.
    if not meta.get("items_sha256"):
        return "the term report has no items_sha256, so its scored items cannot be checked"
    if not items_sha:
        return "the run could not compute the items hash (items file missing or unreadable), so the report is unbound"
    if meta["items_sha256"] != items_sha:
        return "the term report's items_sha256 differs from the items this tier scores"
    if not hyp_sha:
        return "the run knows no hypothesis file hashes (give --terms-system and --terms-control), so the report is unbound"
    bad = [k for k in HYP_KEYS if not meta.get(k) or meta[k] != hyp_sha.get(k)]
    if bad:
        return f"the term report's {', '.join(bad)} differ from the term output files of this run"
    return None


HYP_KEYS = ("system_sha256", "control_sha256")


def term_hyp_hashes(system, control):
    """sha256 of the system and control term output files, or None when either is not a file."""
    got = {"system_sha256": _sha256(system), "control_sha256": _sha256(control)}
    return got if all(got.values()) else None


def term_items_hash(items_path, subset, exclude):
    """sha256 of the term items a tier scores, or None when the items file is missing or unreadable."""
    from evals import terms

    try:
        return terms.items_sha256(terms.load_items(Path(items_path) if items_path else None, subset, exclude))
    except (OSError, ValueError, KeyError):
        return None


def term_exclude_splits(tier_cfg):
    """Term splits the tier leaves out (release: none, others: test). One rule for `main` and the gate."""
    return tuple(tier_cfg.get("term_exclude_splits", ["test"]))


def _judge_need(tier_cfg, mode, verdict, n_set):
    """Segments the tier needs judged in `mode` (judge_n_<mode>, else judge_n); all of a smaller set."""
    need = tier_cfg.get(f"judge_n_{mode}", tier_cfg.get("judge_n")) or 0
    size = n_set if n_set is not None else verdict.get("n_set")
    return min(need, size) if isinstance(size, int) and size > 0 else need


def gate_verdict(
    results,
    tier_cfg,
    term_results=None,
    judge=None,
    calibration_path=None,
    monitors=None,
    latency=None,
    task=None,
    ids=None,
    n_set=None,
    term_items_sha=None,
    term_hyp_sha=None,
):
    """DESIGN "Automatic default gate": guardrails (`evals.gate`), then a promotion claim.

    fail: a guardrail fails. incomplete: a required input is missing. no-promotion: all guardrails
    hold but no claim holds. pass: guardrails hold and a claim holds.
    """
    reasons, missing, usable = [], [], []
    if tier_cfg["require_term_suite"]:
        if term_results is None:
            missing.append("term_suite")
        elif gap := _term_gap(term_results, tier_cfg, task, term_items_sha, term_hyp_sha):
            missing.append(f"term_suite ({gap})")
    if term_results:  # `_meta` is not a class
        term_results = {k: v for k, v in term_results.items() if k != "_meta"}
    judges = [] if judge is None else judge if isinstance(judge, list) else [judge]
    needs = tier_cfg["require_judge"] and (task is None or task in tier_cfg.get("judge_tasks", [task]))
    if task == "stt" and tier_cfg["require_judge"] and "judge_tasks" not in tier_cfg:
        missing.append("judge (incomplete: release needs judge evidence; no STT judge path exists yet)")
    elif not judges and needs:
        missing.append("judge")
    modes = _tier_modes(tier_cfg)
    for j in judges:
        state, msg = _judge_check(
            j,
            calibration_path,
            ids,
            modes,
            bool(tier_cfg.get("require_input_hashes")),
            bool(tier_cfg["require_judge"]),
            tier_cfg,
            n_set,
        )
        if state == "fail":
            reasons.append(msg)
        elif state == "incomplete":
            missing.append(msg)
        if state != "incomplete":
            usable.append(j)
    if judges and needs and task != "stt":  # the tier names the verdict modes it needs (release: both)
        have = {j.get("mode") for j in judges}
        missing += [f"judge (the tier needs a {m} verdict; none given)" for m in modes if m not in have]
    missing += [
        f"metric {m} (a guardrail the tier scores)" for m in gate.required_metrics(tier_cfg, task) if m not in results
    ]
    missing += tier_cfg.get("extra_missing", [])  # inputs a caller found unusable before scoring
    budgets = tier_cfg.get("budgets")
    for k, limit in (budgets or {}).items():  # a budget of None is report-only: nothing is missing
        if limit is not None and ((latency or {}).get("system") or {}).get(k) is None:
            missing.append(f"latency and memory ({k}: the tier sets a budget; no measurement given)")
    ev = gate.evaluate(results, term_results, usable or None, monitors, latency, budgets)
    reasons += ev["legacy"]
    for r in ev["guardrails"]:
        if not r["pass"]:
            sign = "<=" if r["kind"] == "upper" else ">="
            reasons.append(f"guardrail '{r['name']}' failed: bound {r['bound']:+.4f}, needs {sign} {r['margin']:+.4f}")
    claimed = any(c["holds"] for c in ev["claims"])
    verdict = "fail" if reasons else "incomplete" if missing else "pass" if claimed else "no-promotion"
    return {"verdict": verdict, "reasons": reasons, "missing_inputs": missing, **ev}


def _judge_sample(segs, ps, pc, n):
    """Evenly spaced sample of n segments, each with the previous segment as context."""
    idx = list(range(len(segs)))
    if n and len(idx) > n:
        idx = [idx[int(i * len(idx) / n)] for i in range(n)]
    rows = []
    for i in idx:
        s = segs[i]
        prev = segs[i - 1].src if i and segs[i - 1].group == s.group else ""
        rows.append((s, prev, ps.hyps[i], pc.hyps[i]))
    return rows


# neon Medium failed calibration (2026-12-16); neon High passed. See docs/evaluation/eval_v2/judge_calibration_20261216.md.
GATE_JUDGES = ("hydrogen", "neon-high")


# Families that share the judge load by default (terra passed calibration 2026-12-16, see
# docs/evaluation/eval_v2/judge_split_terra_20261216.md). `--judge-split none` gives the older
# setup: the two Gemini judges on all segments plus the codex sample.
DEFAULT_SPLIT: list[str] = ["gemini", "terra"]


def _split_families(split):
    """Map family names (for example ["gemini", "terra"]) to their judges."""
    unknown = [f for f in split if f not in judge_common.FAMILIES]
    if unknown:
        raise ValueError(f"unknown judge family {unknown}; known: {sorted(judge_common.FAMILIES)}")
    return {f: judge_common.FAMILIES[f] for f in split}


def _judge_counts(ids, fams, overlap):
    """Distinct segments each judge is assigned in a split run: its family's share plus the overlap.

    This recomputes the split's own assignment (`assign_families`, default shares); it is not a count of
    what was scored. Use `_scored_counts` for that.
    """
    primary, shared = judge_common.assign_families(ids, list(fams), overlap)
    return {j: len(judge_common.family_ids(primary, shared, f)) for f, js in fams.items() for j in js}


def _scored_counts(rep, fams):
    """(segments each judge scored, segments judged in all), read from the split report where it has them.

    Pairwise: `report["judges"][family][judge]["n"]`; the union is `report["combined"]["n"]`. MQM keeps no
    per-judge count; each judge of a family scores the whole family set (a judge that misses an id raises
    `MissingIdsError`, evals/judge_common.py:84, and `judge_mqm.judge_items` builds a result for every item,
    evals/judge_mqm.py:144-145), so `report["family"][f]["n"]` stands for its judges. The union is
    `combined["n"]`, else the report's `n` when every family has a row (each segment goes to its family). A judge the report gives no count for gets None, and an unknown union is None: the gate marks
    the verdict incomplete.
    """
    by = {}
    for f, js in fams.items():
        for j in js:
            row = ((rep.get("judges") or {}).get(f) or {}).get(j) or {}
            n = row.get("n", ((rep.get("family") or {}).get(f) or {}).get("n"))
            by[j] = n if type(n) is int else None
    union = (rep.get("combined") or {}).get("n")
    if type(union) is not int and all(type(((rep.get("family") or {}).get(f) or {}).get("n")) is int for f in fams):
        union = rep.get("n")  # every family has a row, so each segment was judged by its own family
    return by, union if type(union) is int else None


def run_judges(
    tier_cfg,
    segs,
    ps,
    pc,
    complete=None,
    judges=GATE_JUDGES,
    split=None,
    overlap=judge_common.DEFAULT_OVERLAP,
    calibration_path=None,
):
    """Run the tier judge. Return the dict that fills the judge slot of the gate.

    With `split` (family names) each segment goes to one family by a hash of its id, and `overlap`
    of the segments go to every family (see `judge_pairwise.run_pairwise_split`).
    """
    mode = tier_cfg.get("judge_mode")
    if not mode:
        return None
    rows = _judge_sample(segs, ps, pc, tier_cfg.get("judge_n") or 0)
    if split:
        fams = _split_families(split)
        names = [j for js in fams.values() for j in js]
        cal_path = calibration_path or judge_calibration.DEFAULT_PATH
        calibrated = {j: not judge_calibration.check_judges([j], cal_path) for j in names}
        kw = {"overlap": overlap, "calibrated": calibrated, "complete": complete}
        if mode == "pairwise":
            items = [judge_pairwise.PairItem(s.id, s.src, h, c, s.lang_pair, prev, s.group) for s, prev, h, c in rows]
            rep = judge_pairwise.run_pairwise_split(items, fams, **kw)
        elif mode == "mqm":
            mk = lambda pick: [
                judge_mqm.MqmItem(s.id, s.src, pick(h, c), s.lang_pair, prev, s.refs, s.group) for s, prev, h, c in rows
            ]
            rep = judge_mqm.run_mqm_split(mk(lambda h, c: h), mk(lambda h, c: c), fams, **kw)
        else:
            raise ValueError(f"unknown judge_mode {mode!r}")
        assigned = _judge_counts([r[0].id for r in rows], fams, overlap)
        by, union = _scored_counts(rep, fams)
        return {
            "verdict": rep["verdict"], "judges": names, "mode": mode, "split": list(fams), "report": rep,
            "ids": [r[0].id for r in rows], "n_segments": union, "n_set": len(segs), "overlap": overlap,
            "n_by_judge": by, "n_assigned_by_judge": assigned,
        }  # fmt: skip
    if mode == "pairwise":
        items = [judge_pairwise.PairItem(s.id, s.src, h, c, s.lang_pair, prev, s.group) for s, prev, h, c in rows]
        rep = judge_pairwise.run_pairwise(items, judges, complete=complete)
    elif mode == "mqm":
        mk = lambda pick: [
            judge_mqm.MqmItem(s.id, s.src, pick(h, c), s.lang_pair, prev, s.refs, s.group) for s, prev, h, c in rows
        ]
        rep = judge_mqm.run_mqm(mk(lambda h, c: h), mk(lambda h, c: c), judges, complete=complete)
    else:
        raise ValueError(f"unknown judge_mode {mode!r}")
    return {
        "verdict": rep["verdict"], "judges": list(judges), "mode": mode, "report": rep,
        "ids": [r[0].id for r in rows], "n_segments": len(rows), "n_set": len(segs),
        "n_by_judge": {j: len(rows) for j in judges},  # every judge scored every row
    }  # fmt: skip


def render_md(report):
    lines = [
        f"# Eval v2 report ({report['tier']}, {report['task']})",
        "",
        f"n = {report['n']}, resamples = {report['resamples']}",
        "",
    ]
    lines += ["| metric | system | control | delta (+ is better) | 95% CI | p_holm |", "|---|---|---|---|---|---|"]
    for m, r in report["metrics"].items():
        o = r["overall"]
        lines.append(
            f"| {m} | {o['system_mean']:.4f} | {o['control_mean']:.4f} | {o['delta']:+.4f} "
            f"| [{o['ci_low']:+.4f}, {o['ci_high']:+.4f}] | {o['p_holm']:.3g} |"
        )
    lines += ["", "## Per stratum (delta, 95% CI)", ""]
    for m, r in report["metrics"].items():
        lines.append(
            f"- {m}: "
            + "; ".join(
                f"{st} {v['delta']:+.4f} [{v['ci_low']:+.4f}, {v['ci_high']:+.4f}]" for st, v in r["strata"].items()
            )
        )
    if report.get("stt_terms"):
        lines += ["", "## Glossary-term recall (clips whose reference has a term; delta = system - control)", ""]
        lines += [
            "| class | clips | system | control | delta | 95% CI | lower bound (1-sided) | guardrail (>= -2 pp) |"
        ]
        lines += ["|---|---|---|---|---|---|---|---|"]
        for c, t in report["stt_terms"].items():
            lines.append(
                f"| {c} | {t['n_clips']} | {t['system_recall']:.4f} | {t['control_recall']:.4f} | {t['delta']:+.4f} "
                f"| [{t['ci_low']:+.4f}, {t['ci_high']:+.4f}] | {t['lower_bound_1s']:+.4f} | {'FAIL' if t['regression'] else 'ok'} |"
            )
    g = report["gate"]
    lines += ["", f"## Default gate: {g['verdict']}", ""]
    lines += [f"- {x}" for x in g["reasons"]] + [f"- missing input: {x}" for x in g["missing_inputs"]]
    unbound = [
        f"{a}/{m}" for a, ms in (report.get("score_binding") or {}).items() for m, v in ms.items() if v == "unbound"
    ]
    if unbound:
        lines += ["", "Unbound cached scores (legacy file, not proven to match the outputs): " + ", ".join(unbound)]
    lines += [
        "",
        "### Guardrails (one-sided 95 %, no Holm)",
        "",
        "| guardrail | bound | margin | result |",
        "|---|---|---|---|",
    ]
    for r in g.get("guardrails", []):
        sign = "<=" if r["kind"] == "upper" else ">="
        note = f" ({r['note']})" if r.get("note") else ""
        lines.append(
            f"| {r['name']} | {r['bound']:+.4f} | {sign} {r['margin']:+.4f} | {'ok' if r['pass'] else 'FAIL'}{note} |"
        )
    lines += ["", "### Promotion claims", ""]
    lines += [
        f"- {'HOLDS' if c['holds'] else 'no'}: {c['name']} {c['detail'] or ''}".rstrip() for c in g.get("claims", [])
    ]
    if g.get("report_only"):
        lines += ["", "Report-only (no margin in DESIGN, never a fail reason): " + ", ".join(g["report_only"])]
    return "\n".join(lines) + "\n"


def run_eval(
    task,
    tier,
    segs,
    sys_out,
    ctl_out,
    device="cpu",
    scorers=None,
    normalizer=None,
    term_results=None,
    judge=None,
    tier_cfg=None,
    do_judges=False,
    judge_complete=None,
    calibration_path=None,
    judges=GATE_JUDGES,
    split=None,
    overlap=judge_common.DEFAULT_OVERLAP,
    latency=None,
    hw_tier=None,
    ids=None,
    term_items_sha=None,
    term_hyp_sha=None,
):
    cfg = tier_cfg or TIERS[tier]
    if hw_tier:
        cfg = {**cfg, "budgets": tiers.hw_budgets(hw_tier)}
    if cfg.get("max_segments"):
        segs = segs[: cfg["max_segments"]]
    names = cfg["stt_metrics" if task == "stt" else "mt_metrics"]
    ps, pc = schema.pair(segs, sys_out, "system"), schema.pair(segs, ctl_out, "control")
    stt_terms = None
    if task == "stt" and term_results is None:
        stt_terms = stt_term_results(segs, ps, pc, cfg["resamples"]) or None
        term_results = stt_terms
    s = score_all(task, names, ps, device, scorers, normalizer)
    c = score_all(task, names, pc, device, scorers, normalizer)
    results = compare(task, names, segs, s, c, cfg["resamples"])
    if judge is None and do_judges and task == "mt":
        judge = []
        for m in cfg.get("judge_modes") or [cfg.get("judge_mode")]:
            run_n = cfg.get(f"judge_n_{m}", cfg.get("judge_n"))
            if cfg.get("judge_n_run") is not None:
                run_n = cfg["judge_n_run"]
            mc = {**cfg, "judge_mode": m, "judge_n": run_n}  # --judge-n changes the run, never the gate's need
            j = run_judges(mc, segs, ps, pc, judge_complete, judges, split, overlap, calibration_path)
            named = {k: v for k, v in (ids or {}).items() if k in ("system", "control")}
            judge += [{**j, **named, **({"inputs": judge_inputs(ids)} if judge_inputs(ids) else {})}] if j else []
        judge = judge[0] if len(judge) == 1 else judge or None  # one verdict stays a dict
    monitors = (
        gate.failure_rates([x.src for x in ps.segments], ps.hyps, pc.hyps, [x.lang_pair for x in ps.segments])
        if task == "mt"
        else None
    )
    return {
        "tier": tier,
        **({"hw_tier": hw_tier} if hw_tier else {}),
        "task": task,
        "n": len(segs),
        "resamples": cfg["resamples"],
        "metrics": results,
        "gate": gate_verdict(
            results,
            cfg,
            term_results,
            judge,
            calibration_path,
            monitors,
            latency,
            task,
            ids,
            len(segs),
            term_items_sha,
            term_hyp_sha,
        ),
        "monitors": monitors,
        "judge": judge,
        **({"stt_terms": stt_terms} if stt_terms else {}),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", choices=sorted(TIERS), required=True)
    ap.add_argument("--task", choices=["mt", "stt"], default="mt")
    ap.add_argument("--set", dest="data", required=True)
    ap.add_argument("--system", required=True)
    ap.add_argument("--control", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--system-summary", help="STT only: read the system's gate latency/VRAM from this summary.json")
    ap.add_argument("--control-summary", help="STT only: read the control's gate latency/VRAM from this summary.json")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tier-config", help="YAML file that overrides the tier keys")
    ap.add_argument("--term-results")
    ap.add_argument("--terms-system", help="term-suite outputs of the system (JSONL id, hyp)")
    ap.add_argument("--terms-control", help="term-suite outputs of the control (JSONL id, hyp)")
    ap.add_argument(
        "--term-subset",
        choices=("smoke", "full"),
        help="term items to score; default from the tier (use smoke when only the smoke subset was generated)",
    )
    ap.add_argument("--terms-items", help="term items JSONL (default: $STARK_EVAL_DATA/terms/terms.jsonl)")
    ap.add_argument("--terms-judge", action="store_true", help="let hydrogen judge unsure term items")
    ap.add_argument(
        "--judge-verdict", action="append", help="verdict JSON; give it twice at release (pairwise and mqm)"
    )
    ap.add_argument(
        "--run-judges", action="store_true", help="run the tier judges (screen: pairwise; release: pairwise and MQM)"
    )
    ap.add_argument(
        "--judges", nargs="+", default=list(GATE_JUDGES), help="judge aliases for --run-judges when the split is off"
    )
    ap.add_argument("--judge-split", help="comma list of judge families, for example gemini,terra; 'none' turns it off")
    ap.add_argument("--judge-overlap", type=float, default=judge_common.DEFAULT_OVERLAP,
                    help="fraction of segments that every family judges")  # fmt: skip
    ap.add_argument("--judge-n", type=int,
                    help="segments to judge (default: tier setting); fewer than the tier needs: verdict incomplete")  # fmt: skip
    ap.add_argument("--hw-tier", choices=sorted(tiers.TIER_BUDGETS), default=tiers.DEFAULT_HW_TIER,
                    help="hardware tier whose VRAM budget gates the arm (meta.json beside each --system/--control file)")  # fmt: skip
    a = ap.parse_args(argv)
    test_ledger.enforce([a.data], release=a.tier == "release", tier=a.tier, system=a.system)
    cfg = dict(TIERS[a.tier])
    split = DEFAULT_SPLIT if a.judge_split is None else [f for f in a.judge_split.split(",") if f and f != "none"]
    if a.tier_config:
        import yaml

        cfg.update(yaml.safe_load(Path(a.tier_config).read_text()))
    if a.judge_n is not None:
        cfg["judge_n_run"] = a.judge_n  # how many to judge; the gate still needs the tier's number
    load = lambda p: json.loads(Path(p).read_text()) if p else None
    verdicts = [load(p) for p in a.judge_verdict or []]
    term_results, term_report = load(a.term_results), None
    if isinstance(term_results, dict) and isinstance(term_results.get("gate"), dict):  # a whole terms report
        term_results = term_results["gate"]
    exclude = term_exclude_splits(cfg)
    subset = a.term_subset or cfg.get("term_subset", "full")
    hyp_sha = term_hyp_hashes(a.terms_system, a.terms_control)  # the files this run's term evidence must bind to
    if a.terms_system or a.terms_control:
        if not (a.terms_system and a.terms_control):
            ap.error("--terms-system and --terms-control go together")
        from evals import terms

        terms.enforce_items(
            a.terms_items,
            include_test="test" not in exclude,
            release=a.tier == "release",
            tier=a.tier,
            system=a.system,
            flag="--tier release",
        )
        if not a.term_results:  # with --term-results the report is precomputed: the gate binds it to these files
            if not terms.spacy_available():  # the stemmer fallback is not a gate input (#279)
                ap.error("spaCy es_core_news_md is not installed in this interpreter; use the stark-eval venv")
            term_report = terms.run_terms(
                a.terms_items,
                a.terms_system,
                a.terms_control,
                subset,
                terms.hydrogen_judge() if a.terms_judge else None,
                exclude_splits=exclude,  # screens never score test items
            )
            term_results = term_report["gate"]
    if (a.system_summary or a.control_summary) and a.task != "stt":
        ap.error("--system-summary and --control-summary are for --task stt")
    items_sha = term_items_hash(a.terms_items, cfg.get("term_subset", "full"), exclude)
    report = run_eval(
        a.task,
        a.tier,
        schema.load_dataset(a.data),
        schema.load_outputs(a.system),
        schema.load_outputs(a.control),
        a.device,
        term_results=term_results,
        judge=(verdicts if len(verdicts) > 1 else verdicts[0]) if verdicts else None,
        ids={"system": a.system, "control": a.control} | _input_ids(a),
        tier_cfg=cfg,
        do_judges=a.run_judges,
        judges=tuple(a.judges),
        split=split,
        overlap=a.judge_overlap,
        latency=latency_from_meta(
            Path(a.system).parent,
            Path(a.control).parent,
            Path(a.system).stem,
            Path(a.control).stem,
            system_summary=a.system_summary,
            control_summary=a.control_summary,
        ),
        hw_tier=a.hw_tier,
        term_items_sha=items_sha,
        term_hyp_sha=hyp_sha,
    )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if term_report is not None:
        report["terms"] = term_report
    if a.system_summary or a.control_summary:  # trace which summaries fed the latency and VRAM inputs
        report["latency_summaries"] = {"system": a.system_summary, "control": a.control_summary}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    (out / "report.md").write_text(render_md(report))
    print(f"gate: {report['gate']['verdict']}  ->  {out}")
    return 0 if report["gate"]["verdict"] != "fail" else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Judge calibration. Replaces human calibration of the LLM judges.

Take correct translations, inject one known error per copy, and ask the MQM
judge to annotate both the changed copies and the unchanged controls.
Per judge, report:
  - sensitivity per error type (flagged any error);
  - severity calibration (flagged at the expected severity or higher);
  - the false-alarm rate on controls (a major or critical error on a correct caption).
A judge passes when sensitivity >= 0.90 and severity calibration >= 0.80 on each
critical type (negation, omission, wrong name, term swap), and the false-alarm
rate is <= 0.10. `check_judges` refuses a failed or missing calibration.

    python -m evals.judge_calibration --judges hydrogen neon --out evals/calibration/calibration.json
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from evals import judge_common as jc
from evals import judge_mqm, llm, stats

FIXTURE = Path(__file__).parent / "fixtures" / "calibration_en_es.jsonl"
DEFAULT_PATH = Path(__file__).parent / "calibration" / "calibration.json"

CRITICAL_TYPES = ("negation", "omission", "wrong_name", "term_swap")
OTHER_TYPES = ("number_change", "register", "untranslated")
ALL_TYPES = CRITICAL_TYPES + OTHER_TYPES
# Lowest severity that counts as correct for each type.
MIN_SEVERITY = {t: "major" for t in CRITICAL_TYPES} | {"number_change": "major", "register": "minor",
                                                      "untranslated": "minor"}  # fmt: skip
SENS_MIN, SEV_MIN, FALSE_ALARM_MAX = 0.90, 0.80, 0.10
_RANK = {"minor": 1, "major": 2, "critical": 3}


@dataclass(frozen=True)
class Pair:
    id: str
    src: str
    tgt: str  # a correct translation


# ---------------------------------------------------------------- perturbations
_TERMS = {"Jacobo": "Santiago", "Santiago": "Jacobo", "pacto": "contrato", "alianza": "contrato",
          "justificación": "santificación", "santificación": "justificación", "propiciación": "satisfacción",
          "arrepentimiento": "remordimiento", "expiación": "reconciliación"}  # fmt: skip
_NAMES = {"Pablo": "Pedro", "Pedro": "Pablo", "Moisés": "Abraham", "Abraham": "Moisés", "David": "Salomón",
          "Juan": "Marcos", "Josué": "Caleb", "Elías": "Eliseo", "Noé": "Lot", "Timoteo": "Tito"}  # fmt: skip
_NUMBERS = {"dos": "cinco", "tres": "siete", "cuatro": "nueve", "cinco": "dos", "siete": "tres",
            "diez": "veinte", "doce": "siete", "cuarenta": "cuatro", "mil": "cien", "cien": "mil"}  # fmt: skip
_TU_FORMS = {"tienes": "tiene", "eres": "es", "puedes": "puede", "debes": "debe", "quieres": "quiere",
             "sabes": "sabe", "haces": "hace", "estás": "está", "necesitas": "necesita", "tú": "usted"}  # fmt: skip
_VERBS = r"(es|fue|son|era|eran|tiene|tienen|puede|pueden|debe|deben|hay|está|están|ha|han|hemos|dice|dijo|quiere)"


def _sub_first(text: str, table: dict[str, str]) -> str | None:
    """Replace the earliest whole-word match of any key. None when nothing matches."""
    best = None
    for k in table:
        m = re.search(rf"(?<!\w){re.escape(k)}(?!\w)", text)
        if m and (best is None or m.start() < best[0].start()):
            best = (m, k)
    if not best:
        return None
    m, k = best
    return text[: m.start()] + table[k] + text[m.end() :]


def p_term_swap(p: Pair) -> str | None:
    return _sub_first(p.tgt, _TERMS)


def p_wrong_name(p: Pair) -> str | None:
    return _sub_first(p.tgt, _NAMES)


def p_number_change(p: Pair) -> str | None:
    if (m := re.search(r"\d+", p.tgt)) and len(m.group()) < 5:
        return p.tgt[: m.start()] + str(int(m.group()) + 3) + p.tgt[m.end() :]
    return _sub_first(p.tgt, _NUMBERS)


def p_register(p: Pair) -> str | None:
    return _sub_first(p.tgt, _TU_FORMS)


def p_negation(p: Pair) -> str | None:
    if m := re.search(r"(?<!\w)[Nn]o (?=\w)", p.tgt):
        out = p.tgt[: m.start()] + p.tgt[m.end() :]
        return out[0].upper() + out[1:] if m.start() == 0 else out
    if m := re.search(rf"(?<!\w){_VERBS}(?!\w)", p.tgt):
        return p.tgt[: m.start()] + "no " + p.tgt[m.start() :]
    return None


def p_omission(p: Pair) -> str | None:
    for sep in (", ", " y ", " porque ", " pero ", " para "):
        if sep in p.tgt:
            head, tail = p.tgt.split(sep, 1)
            if len(head.split()) >= 3 and len(tail.split()) >= 3:
                return head.rstrip(",;") + "."
    return None


def p_untranslated(p: Pair) -> str | None:
    en = re.findall(r"[\w']+", p.src)
    words = p.tgt.rstrip(".!?").split()
    if len(en) < 3 or len(words) < 5:
        return None
    return " ".join([*words[:-3], *en[-3:]]) + p.tgt[len(p.tgt.rstrip(".!?")) :]


RULES: dict[str, Callable[[Pair], str | None]] = {
    "negation": p_negation, "omission": p_omission, "wrong_name": p_wrong_name, "term_swap": p_term_swap,
    "number_change": p_number_change, "register": p_register, "untranslated": p_untranslated,
}  # fmt: skip


def perturb(pairs: Sequence[Pair], per_type: int = 15) -> dict[str, list[tuple[Pair, str]]]:
    """Apply each rule. Return {type: [(pair, perturbed text)]}, at most `per_type` each, ordered by id."""
    out: dict[str, list[tuple[Pair, str]]] = {t: [] for t in ALL_TYPES}
    for p in sorted(pairs, key=lambda x: x.id):
        for t, rule in RULES.items():
            if len(out[t]) < per_type and (new := rule(p)) and new != p.tgt:
                out[t].append((p, new))
    return out


_PERTURB_SCHEMA = {
    "type": "object",
    "required": ["results"],
    "properties": {"results": {"type": "array", "items": {"type": "object", "required": ["id", "text"]}}},
}


def llm_perturb(model: str, pairs: Sequence[Pair], etype: str, complete=None) -> list[tuple[Pair, str]]:
    """Ask a model to inject one error of `etype` where no rule applies. Optional."""
    rows = [{"id": p.id, "es": p.tgt} for p in pairs]
    desc = etype.replace("_", " ")

    def prompt(chunk):
        return (f"Edit each Spanish sentence to contain exactly one error of type: {desc}. Change as little as "
                'possible. Return JSON {"results": [{"id": ..., "text": <edited sentence>}]}, one per id.\n'
                + "\n".join(json.dumps(r, ensure_ascii=False) for r in chunk))  # fmt: skip

    got = jc.call_batches(model, rows, prompt, _PERTURB_SCHEMA, complete=complete)
    by_id = {p.id: p for p in pairs}
    return [(by_id[i], r["text"]) for i, r in got.items() if r["text"] != by_id[i].tgt]


# ---------------------------------------------------------------- scoring
def build_items(pairs: Sequence[Pair], perturbed: dict[str, list[tuple[Pair, str]]]) -> list[judge_mqm.MqmItem]:
    items = [judge_mqm.MqmItem(f"{p.id}:ctl", p.src, p.tgt) for p in pairs]
    for t, lst in perturbed.items():
        items += [judge_mqm.MqmItem(f"{p.id}:{t}", p.src, new) for p, new in lst]
    return jc.stable_shuffle(items, 1)


def score_judge(results: Sequence[judge_mqm.MqmResult]) -> dict:
    by = {r.id: r for r in results}
    types: dict[str, dict] = {}
    for t in ALL_TYPES:
        rs = [r for i, r in by.items() if i.endswith(f":{t}")]
        if not rs:
            continue
        need = _RANK[MIN_SEVERITY[t]]
        flagged = sum(bool(r.errors) for r in rs)
        sev_ok = sum(any(_RANK[e["severity"]] >= need for e in r.errors) for r in rs)
        lo, hi = stats.wilson_ci(flagged, len(rs))
        types[t] = {"n": len(rs), "flagged": flagged, "sensitivity": flagged / len(rs), "ci": [lo, hi],
                    "severity_ok": sev_ok / len(rs), "mean_penalty": sum(r.penalty for r in rs) / len(rs)}  # fmt: skip
    ctl = [r for i, r in by.items() if i.endswith(":ctl")]
    fa = sum(r.has_major for r in ctl)
    out = {
        "types": types,
        "controls": {
            "n": len(ctl),
            "false_alarm": fa / len(ctl) if ctl else None,
            "any_error_rate": sum(bool(r.errors) for r in ctl) / len(ctl) if ctl else None,
            "mean_penalty": sum(r.penalty for r in ctl) / len(ctl) if ctl else None,
        },
    }
    fails = [f"{t}: sensitivity {types[t]['sensitivity']:.2f} < {SENS_MIN}" for t in CRITICAL_TYPES
             if t in types and types[t]["sensitivity"] < SENS_MIN]  # fmt: skip
    fails += [f"{t}: severity {types[t]['severity_ok']:.2f} < {SEV_MIN}" for t in CRITICAL_TYPES
              if t in types and types[t]["severity_ok"] < SEV_MIN]  # fmt: skip
    fails += [f"missing critical type {t}" for t in CRITICAL_TYPES if t not in types]
    if out["controls"]["false_alarm"] is None or out["controls"]["false_alarm"] > FALSE_ALARM_MAX:
        fails.append(f"false alarm {out['controls']['false_alarm']} > {FALSE_ALARM_MAX}")
    out |= {"pass": not fails, "failures": fails}
    return out


def calibrate(pairs: Sequence[Pair], judges: Sequence[str], per_type: int = 15, complete=None) -> dict:
    perturbed = perturb(pairs, per_type)
    items = build_items(pairs, perturbed)
    result = {"date": datetime.now(UTC).isoformat(), "n_pairs": len(pairs), "n_items": len(items),
              "per_type": {t: len(v) for t, v in perturbed.items()}, "judges": {}}  # fmt: skip
    for j in judges:
        _, mid = llm.resolve_model(j)
        before = llm.summarize_log().get(mid, {}).get("tokens", 0)
        t0 = time.monotonic()
        res = judge_mqm.judge_items(j, items, complete=complete)
        entry = score_judge(res)
        entry |= {"model": mid, "seconds": round(time.monotonic() - t0, 1),
                  "tokens": llm.summarize_log().get(mid, {}).get("tokens", 0) - before}  # fmt: skip
        result["judges"][j] = entry
    return result


# ---------------------------------------------------------------- storage and gate check
def load_pairs(path: str | Path = FIXTURE) -> list[Pair]:
    rows = [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
    return [Pair(r["id"], r["src"], r["tgt"]) for r in rows]


def pairs_from_segments(segs) -> list[Pair]:
    """Use the reference side of an `evals.schema` set (en-es only)."""
    return [Pair(s.id, s.src, s.refs[0]) for s in segs if s.lang_pair == "en-es"]


def write_calibration(result: dict, path: str | Path = DEFAULT_PATH) -> None:
    """Merge into the file: each judge keeps only its latest entry."""
    p = Path(path)
    cur = json.loads(p.read_text()) if p.exists() else {"judges": {}}
    for j, e in result["judges"].items():
        cur["judges"][j] = {**e, "date": result["date"], "n_items": result["n_items"]}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cur, indent=2, ensure_ascii=False) + "\n")


def check_judges(names: Sequence[str], path: str | Path = DEFAULT_PATH) -> list[str]:
    """Return problems. Empty list means every judge has a passing latest calibration.

    codex is a cross-check, never a gate input, so it is not required to be calibrated.
    """
    p = Path(path)
    try:
        cal = json.loads(p.read_text())["judges"]
    except (OSError, ValueError, KeyError):
        return [f"no calibration file at {p}"] if names else []
    problems = []
    for n in names:
        if n in ("codex", "claude"):
            continue
        e = cal.get(n)
        if e is None:
            problems.append(f"judge '{n}' has no calibration")
        elif not e.get("pass"):
            problems.append(f"judge '{n}' failed calibration ({'; '.join(e.get('failures', [])[:2])})")
        elif e.get("model") and e["model"] != (now := llm.resolve_model(n)[1]):
            problems.append(f"judge '{n}' was calibrated as {e['model']!r}, but it now runs as {now!r}")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--judges", nargs="+", default=list(judge_mqm.JUDGES))
    ap.add_argument("--data", default=str(FIXTURE), help="JSONL of {id, src, tgt}")
    ap.add_argument("--per-type", type=int, default=15)
    ap.add_argument("--out", default=str(DEFAULT_PATH))
    a = ap.parse_args(argv)
    res = calibrate(load_pairs(a.data), a.judges, a.per_type)
    write_calibration(res, a.out)
    for j, e in res["judges"].items():
        print(j, "PASS" if e["pass"] else "FAIL", e["failures"], f"{e['seconds']}s {e['tokens']} tok")
    return 0 if all(e["pass"] for e in res["judges"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())

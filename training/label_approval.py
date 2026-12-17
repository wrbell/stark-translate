"""Approval check for labels that an LLM judge pair approved (no human reviewer).

A row is approved when both judges (hydrogen and neon-high) ran the MQM check
on the exact Spanish text and found no major or critical error. The row holds
a compact copy of the verdicts. A sidecar file (`judge_records.jsonl`) holds the
full judge output. When the sidecar is given, a record must exist for every row.

The module uses only the standard library, so trainers can import it before any
GPU import.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path

LABEL_SOURCE = "llm_judge_approved"
REQUIRED_JUDGES = ("hydrogen", "neon-high")
BAD_SEVERITIES = ("major", "critical")
SEVERITIES = ("minor", "major", "critical")


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _check_judge(name: str, rec: object) -> None:
    if not isinstance(rec, Mapping):
        raise ValueError(f"approval: no record for judge {name}")
    if not str(rec.get("model_id", "")).strip():
        raise ValueError(f"approval: judge {name} has no model_id")
    errors = rec.get("errors")
    if not isinstance(errors, list):
        raise ValueError(f"approval: judge {name} has no errors list")
    for e in errors:
        sev = e.get("severity") if isinstance(e, Mapping) else None
        if sev not in SEVERITIES:
            raise ValueError(f"approval: judge {name} has an error with severity {sev!r}")
        if sev in BAD_SEVERITIES:
            raise ValueError(f"approval: judge {name} found a {sev} error")


def validate_row(row: Mapping, records: Mapping[str, Mapping] | None = None, *, text_key: str = "es") -> None:
    """Raise ValueError unless ``row`` carries a strict two-judge approval.

    With ``records`` (id to sidecar record), the record must exist, name the same text and
    hold the same verdicts as the row.
    """
    if row.get("label_source") != LABEL_SOURCE:
        raise ValueError(f"approval: label_source is {row.get('label_source')!r}, not {LABEL_SOURCE}")
    if sorted(row.get("approved_by") or []) != sorted(REQUIRED_JUDGES):
        raise ValueError(f"approval: approved_by must be {list(REQUIRED_JUDGES)}")
    ap = row.get("approval")
    if not isinstance(ap, Mapping):
        raise ValueError("approval: row has no approval record")
    for key in ("prompt_sha256", "date", "text_sha256"):
        if not ap.get(key):
            raise ValueError(f"approval: missing {key}")
    text = row.get(text_key)
    if not isinstance(text, str) or text_sha256(text) != ap["text_sha256"]:
        raise ValueError("approval: the text changed after approval")
    judges = ap.get("judges")
    if not isinstance(judges, Mapping):
        raise ValueError("approval: missing judges")
    for name in REQUIRED_JUDGES:
        _check_judge(name, judges.get(name))
    rid = row.get("approval_record")
    if not rid:
        raise ValueError("approval: missing approval_record id")
    if records is None:
        return
    rec = records.get(rid)
    if rec is None:
        raise ValueError(f"approval: no sidecar record {rid}")
    if rec.get("text_sha256") != ap["text_sha256"]:
        raise ValueError(f"approval: sidecar record {rid} names other text")
    for name in REQUIRED_JUDGES:
        _check_judge(name, (rec.get("judges") or {}).get(name))
        mine = [e["severity"] for e in judges[name]["errors"]]
        theirs = [e["severity"] for e in rec["judges"][name]["errors"]]
        if mine != theirs:
            raise ValueError(f"approval: sidecar record {rid} disagrees with the row for {name}")


def validate_rows(
    rows: Iterable[Mapping], records: Mapping[str, Mapping] | None = None, *, text_key: str = "es"
) -> int:
    n = 0
    for i, row in enumerate(rows):
        try:
            validate_row(row, records, text_key=text_key)
        except ValueError as exc:
            raise ValueError(f"row {i}: {exc}") from exc
        n += 1
    return n


def load_records(path: str | Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                out[rec["id"]] = rec
    return out

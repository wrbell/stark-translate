"""Data schemas for Eval v2 and their loaders.

A data set is a JSONL file with one segment per line:
    {"id": str, "stratum": str, "src": str, "src_asr": str?, "refs": [str, ...],
     "lang_pair": "en-es" | "es-en", "group": str?}
A system output is a JSONL file with one line per segment: {"id": str, "hyp": str}.
`group` is the cluster key for the cluster bootstrap (for example a sermon id).
For STT sets, `src` is the audio path or id and `refs[0]` is the reference text.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

LANG_PAIRS = ("en-es", "es-en")


class SchemaError(ValueError):
    """A data set or output file does not match the schema."""


@dataclass(frozen=True)
class Segment:
    id: str
    stratum: str
    src: str
    refs: tuple[str, ...]
    lang_pair: str
    src_asr: str | None = None
    group: str | None = None


@dataclass(frozen=True)
class Output:
    id: str
    hyp: str


@dataclass
class Pairing:
    """Segments aligned with one system's hypotheses, in data set order."""

    segments: list[Segment] = field(default_factory=list)
    hyps: list[str] = field(default_factory=list)


def _read_jsonl(path: str | Path) -> list[tuple[int, dict]]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SchemaError(f"{path}:{n}: invalid JSON: {exc}") from exc
            if not isinstance(obj, dict):
                raise SchemaError(f"{path}:{n}: each line must be a JSON object")
            rows.append((n, obj))
    return rows


def parse_segment(obj: dict, where: str = "segment") -> Segment:
    for key in ("id", "stratum", "src", "refs", "lang_pair"):
        if key not in obj:
            raise SchemaError(f"{where}: missing field '{key}'")
    refs = obj["refs"]
    if not isinstance(refs, list) or not refs or not all(isinstance(r, str) for r in refs):
        raise SchemaError(f"{where}: 'refs' must be a non-empty list of strings")
    if obj["lang_pair"] not in LANG_PAIRS:
        raise SchemaError(f"{where}: lang_pair must be one of {LANG_PAIRS}")
    for key in ("id", "stratum", "src"):
        if not isinstance(obj[key], str) or (key != "src" and not obj[key]):
            raise SchemaError(f"{where}: '{key}' must be a string")
    return Segment(
        id=obj["id"],
        stratum=obj["stratum"],
        src=obj["src"],
        refs=tuple(refs),
        lang_pair=obj["lang_pair"],
        src_asr=obj.get("src_asr"),
        group=obj.get("group"),
    )


def load_dataset(path: str | Path) -> list[Segment]:
    segments = [parse_segment(obj, f"{path}:{n}") for n, obj in _read_jsonl(path)]
    seen: set[str] = set()
    for seg in segments:
        if seg.id in seen:
            raise SchemaError(f"{path}: duplicate segment id '{seg.id}'")
        seen.add(seg.id)
    if not segments:
        raise SchemaError(f"{path}: empty data set")
    return segments


def load_outputs(path: str | Path) -> dict[str, str]:
    outputs: dict[str, str] = {}
    for n, obj in _read_jsonl(path):
        if not isinstance(obj.get("id"), str) or not isinstance(obj.get("hyp"), str):
            raise SchemaError(f"{path}:{n}: need string fields 'id' and 'hyp'")
        if obj["id"] in outputs:
            raise SchemaError(f"{path}:{n}: duplicate id '{obj['id']}'")
        outputs[obj["id"]] = obj["hyp"]
    return outputs


def pair(segments: list[Segment], outputs: dict[str, str], name: str = "system") -> Pairing:
    """Align outputs to the data set. Missing ids are an error, never skipped."""
    missing = [s.id for s in segments if s.id not in outputs]
    if missing:
        raise SchemaError(f"{name}: {len(missing)} segments have no output, first: {missing[:3]}")
    return Pairing(list(segments), [outputs[s.id] for s in segments])

"""Streaming metrics from session event logs.

Input: a JSONL file, or a list of dicts, of events in time order. Each event
needs a time and a kind; other fields are optional. The reader accepts these
spellings (schema tolerant):

  kind:   "event", "type" or "kind" in {"partial", "final", "speech_start", "speech_end"}
  time:   "t_ms", or "t" / "ts" / "timestamp" in seconds (all converted to ms)
  unit:   "utterance_id", "chunk_id" or "id"; groups the events of one utterance
  text:   "text", or "english" / "spanish" for finals
  extra:  "speech_end_to_final_ms" on a final (schema 2 server latency, used if present)

Definitions
  time_to_first_partial_ms: first partial time minus speech_start, per utterance
    (needs a speech_start event; otherwise relative to the utterance's first event).
  final latency: speech_end_to_final_ms if present, else final time minus speech_end.
  partial stability: over each utterance, partial k+1 is compared with partial k.
    The committed text is the longest common prefix. Chars of partial k beyond that
    prefix are "revised". Stability = 1 - revised chars / chars shown (over all
    partials except the last).
  flicker per second: count of displayed-text rewrites that are not pure appends,
    divided by the span of partials in seconds (summed over utterances).
"""

from __future__ import annotations

import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def _kind(e: dict):
    return e.get("event") or e.get("type") or e.get("kind")


def _time_ms(e: dict):
    if "t_ms" in e:
        return float(e["t_ms"])
    for key in ("t", "ts", "timestamp"):
        if isinstance(e.get(key), int | float):
            return float(e[key]) * 1000.0
    return None


def _text(e: dict) -> str:
    for key in ("text", "english", "spanish"):
        if isinstance(e.get(key), str):
            return e[key]
    return ""


def _uid(e: dict):
    for key in ("utterance_id", "chunk_id", "id"):
        if key in e:
            return e[key]
    return "_"


def load_events(path: str | Path) -> list[dict]:
    events = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    events.append(obj)
    return events


def _pct(values: list[float], q: float):
    return float(np.percentile(values, q)) if values else None


def _common_prefix(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    return n


def stream_metrics(events: list[dict]) -> dict:
    by_utt: dict = defaultdict(list)
    for e in events:
        if _kind(e) in ("partial", "final", "speech_start", "speech_end") and _time_ms(e) is not None:
            by_utt[_uid(e)].append(e)
    first_partial, final_lat = [], []
    shown = revised = rewrites = 0
    span_s = 0.0
    for evs in by_utt.values():
        evs.sort(key=_time_ms)
        start = next((_time_ms(e) for e in evs if _kind(e) == "speech_start"), _time_ms(evs[0]))
        end = next((_time_ms(e) for e in evs if _kind(e) == "speech_end"), None)
        partials = [e for e in evs if _kind(e) == "partial"]
        if partials:
            first_partial.append(_time_ms(partials[0]) - start)
        for e in evs:
            if _kind(e) != "final":
                continue
            lat = e.get("speech_end_to_final_ms")
            if isinstance(lat, int | float) and not math.isnan(lat):
                final_lat.append(float(lat))
            elif end is not None:
                final_lat.append(_time_ms(e) - end)
        texts = [_text(e) for e in partials]
        for prev, cur in itertools.pairwise(texts):
            keep = _common_prefix(prev, cur)
            shown += len(prev)
            revised += len(prev) - keep
            if keep < len(prev):
                rewrites += 1
        if len(partials) > 1:
            span_s += (_time_ms(partials[-1]) - _time_ms(partials[0])) / 1000.0
    return {
        "utterances": len(by_utt),
        "time_to_first_partial_ms": {
            "p50": _pct(first_partial, 50),
            "p95": _pct(first_partial, 95),
            "n": len(first_partial),
        },
        "final_latency_ms": {
            "p50": _pct(final_lat, 50),
            "p95": _pct(final_lat, 95),
            "p99": _pct(final_lat, 99),
            "n": len(final_lat),
        },
        "partial_stability": (1 - revised / shown) if shown else None,
        "flicker_per_s": (rewrites / span_s) if span_s > 0 else None,
    }

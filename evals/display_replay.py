"""Reconstruct caption broadcasts from session logs for display evaluation."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from evals.metrics_stream import load_events, stream_metrics


@dataclass
class Event:
    at_ms: float
    message: dict


@dataclass
class Replay:
    session: str
    source_lang: str
    events: list[Event]
    metric_events: list[dict]
    display_ack_count: int = 0


def _wall(row: dict) -> float | None:
    value = row.get("ts") or row.get("timestamp")
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value).timestamp() * 1000
    except ValueError:
        return None


def load_session(session: str, directory: str | Path = "metrics") -> Replay:
    if Path(session).name != session or session in ("", ".", ".."):
        raise ValueError("invalid session ID")
    root = Path(directory)
    paths = [root / f"{kind}_{session}.jsonl" for kind in ("partials", "diagnostics")]
    if not all(p.is_file() for p in paths):
        raise FileNotFoundError("session requires partials and diagnostics JSONL files")
    partials, diagnostics = (load_events(p) for p in paths)
    finals = [r for r in diagnostics if "chunk_id" in r and isinstance(r.get("spanish_gemma"), str)]
    rows = [(r, True) for r in partials] + [(r, False) for r in finals]
    if not rows:
        raise ValueError("session contains no caption text")
    source = next((r.get("source_lang") for r, _ in rows if r.get("source_lang")), "en")

    # Session monotonic timestamps are comparable across files. Wall time is a
    # fallback only when every caption has one, never mix clock domains.
    def monotonic(row, partial):
        return row.get("emitted_at_ms") if partial else (row.get("timing_stages_ms") or {}).get("final_ready")

    use_mono = all(isinstance(monotonic(r, p), int | float) for r, p in rows)
    timed = []
    for row, partial in rows:
        timestamp = monotonic(row, partial) if use_mono else _wall(row)
        if timestamp is None:
            raise ValueError("caption timestamps do not share a usable clock")
        timed.append((float(timestamp), row, partial))
    timed.sort(key=lambda x: x[0])
    origin = timed[0][0]
    events, metric_events = [], []
    for timestamp, row, partial in timed:
        uid = row.get("utterance_id")
        if uid is None:
            uid = row.get("chunk_id")
        if partial:
            src = row.get("text_en" if source == "en" else "text_es", "")
            tgt = row.get("text_es" if source == "en" else "text_en", "")
        else:
            src, tgt = row.get("english", ""), row["spanish_gemma"]
        message = {
            **row,
            "type": "translation",
            "stage": "partial" if partial else "complete",
            "session_id": session,
            "chunk_id": row.get("chunk_id", uid),
            "english": src,
            "spanish_a": tgt,
            "spanish_b": None,
        }
        events.append(Event(timestamp - origin, message))
        item = {
            "event": "partial" if partial else "final",
            "t_ms": timestamp,
            "utterance_id": uid,
            "text": tgt,
            "speech_end_to_final_ms": row.get("speech_end_to_final_ms"),
        }
        metric_events.append(item)
        if partial and isinstance(row.get("speech_start_to_partial_ms"), int | float):
            metric_events.append(
                {"event": "speech_start", "t_ms": timestamp - row["speech_start_to_partial_ms"], "utterance_id": uid}
            )
        elif partial and use_mono and isinstance(row.get("captured_start_at_ms"), int | float):
            metric_events.append({"event": "speech_start", "t_ms": row["captured_start_at_ms"], "utterance_id": uid})
    ack_path = root / f"display_metrics_{session}.jsonl"
    acknowledgments = load_events(ack_path) if ack_path.is_file() else []
    return Replay(session, source, events, metric_events, len(acknowledgments))


def metrics(replay: Replay) -> dict:
    return stream_metrics(replay.metric_events)


async def send_events(socket, replay: Replay, speed: float = 1.0) -> None:
    if speed <= 0:
        raise ValueError("speed must be positive")
    await socket.send(
        json.dumps(
            {
                "type": "lang_config",
                "session_id": replay.session,
                "source_lang": replay.source_lang,
                "target_lang": "es" if replay.source_lang == "en" else "en",
                "source_label": "English" if replay.source_lang == "en" else "Español",
                "target_label": "Español" if replay.source_lang == "en" else "English",
            }
        )
    )
    loop = asyncio.get_running_loop()
    start = loop.time()
    for event in replay.events:
        await asyncio.sleep(max(0, start + event.at_ms / 1000 / speed - loop.time()))
        await socket.send(json.dumps(event.message, ensure_ascii=False))

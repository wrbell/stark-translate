"""Caption event log: a monotonic ``seq`` per event and resync snapshots."""

from __future__ import annotations

from collections import deque


def is_final(message: dict) -> bool:
    return message.get("type") == "translation" and message.get("stage", "complete") == "complete"


def _utterance(message: dict):
    uid = message.get("utterance_id")
    return message.get("chunk_id") if uid is None else uid


class CaptionLog:
    """Monotonic ``seq`` for every event, plus a bounded window of finals."""

    def __init__(self, window: int = 64):
        self.window = window
        self.seq = 0
        self.finals: deque[dict] = deque()
        self.preview: dict | None = None
        self.evicted_through = 0

    def stamp(self, message: dict) -> int:
        self.seq += 1
        message["seq"] = self.seq
        if is_final(message):
            self.finals.append(dict(message))
            while len(self.finals) > self.window:
                self.evicted_through = self.finals.popleft()["seq"]
            if self.preview is not None and _utterance(self.preview) == message.get("utterance_id"):
                self.preview = None
        elif message.get("type") == "translation" and message.get("stage") == "partial":
            self.preview = dict(message)
        elif (
            message.get("type") == "utterance_discarded"
            and self.preview is not None
            and _utterance(self.preview) == message.get("utterance_id")
        ):
            self.preview = None
        return self.seq

    def snapshot(self, last_seq: int = 0, session_id: str | None = None) -> dict:
        """Finals newer than ``last_seq`` plus the live preview, oldest first."""
        reset = last_seq > self.seq  # client is ahead of this log
        if reset:
            last_seq = 0
        events = [dict(m) for m in self.finals if m["seq"] > last_seq]
        if self.preview is not None and self.preview["seq"] > last_seq:
            events.append(dict(self.preview))
        return {
            "type": "snapshot",
            "session_id": session_id,
            "seq": self.seq,
            "gap": last_seq < self.evicted_through,
            "reset": reset,
            "events": events,
        }

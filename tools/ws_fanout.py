"""Caption event log, snapshots and bounded per-client send queues.

No websocket import: clients are duck-typed (``await send(text)``,
``await close(code=..., reason=...)``) so tests run without a network.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections import deque
from collections.abc import Callable
from typing import Any

PREVIEW = "preview"  # newest wins; dropped first
LOSSY = "lossy"  # periodic stats; dropped after previews
RELIABLE = "reliable"  # finals and control events; never dropped


def classify(message: dict) -> str:
    kind, stage = message.get("type"), message.get("stage")
    if kind == "translation_stream" or (kind == "translation" and stage == "partial"):
        return PREVIEW
    if kind == "rolling_stats":
        return LOSSY
    return RELIABLE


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
        elif classify(message) == PREVIEW and message.get("type") == "translation":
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


class _Client:
    def __init__(self, ws):
        self.ws = ws
        self.queue: deque[tuple[str, dict | None, str, float]] = deque()
        self.ready = asyncio.Event()
        self.task: asyncio.Task | None = None
        self.closed = False


class Fanout:
    """One bounded queue and one writer task per client."""

    def __init__(
        self,
        *,
        maxsize: int = 64,
        send_timeout: float = 5.0,
        before_send: Callable | None = None,
        allow_message: Callable | None = None,
        on_close: Callable | None = None,
        on_drop: Callable | None = None,
    ):
        if maxsize < 1 or send_timeout <= 0:
            raise ValueError("maxsize and send_timeout must be positive")
        self.maxsize, self.send_timeout = maxsize, send_timeout
        self.before_send = before_send or (lambda *a: None)
        self.allow_message = allow_message or (lambda m: True)
        self.on_close = on_close or (lambda *a: None)
        self.on_drop = on_drop or (lambda *a: None)
        self._clients: dict[Any, _Client] = {}
        self._closers: set[asyncio.Task] = set()

    def __len__(self):
        return len(self._clients)

    def add(self, ws) -> None:
        if ws in self._clients:
            return
        state = _Client(ws)
        self._clients[ws] = state
        state.task = asyncio.create_task(self._write(state))

    def publish(self, message: dict) -> None:
        text, kind = json.dumps(message), classify(message)
        for state in list(self._clients.values()):
            self._put(state, kind, message, text)

    def send_to(self, ws, message: dict) -> None:
        """Queue a per-client message (snapshot, lang_config) as reliable."""
        state = self._clients.get(ws)
        if state is not None:
            self._put(state, RELIABLE, None, json.dumps(message))

    def _put(self, state: _Client, kind: str, message: dict | None, text: str) -> None:
        if state.closed:
            return
        if len(state.queue) >= self.maxsize:
            for victim in (PREVIEW, LOSSY):
                index = next((i for i, item in enumerate(state.queue) if item[0] == victim), None)
                if index is not None:
                    del state.queue[index]
                    self.on_drop(state.ws, victim)
                    break
            else:
                if kind != RELIABLE:
                    self.on_drop(state.ws, kind)
                    return
                self._close(state, "slow client: reliable queue full")
                return
        state.queue.append((kind, message, text, time.perf_counter()))
        state.ready.set()

    def _close(self, state: _Client, reason: str) -> None:
        if state.closed:
            return
        state.closed = True
        state.queue.clear()
        self._clients.pop(state.ws, None)
        self.on_close(state.ws, RuntimeError(reason))
        if state.task is not None and state.task is not asyncio.current_task():
            state.task.cancel()
        closer = asyncio.create_task(self._shutdown(state.ws, reason))
        self._closers.add(closer)
        closer.add_done_callback(self._closers.discard)

    async def _shutdown(self, ws, reason: str) -> None:
        with contextlib.suppress(Exception):
            await asyncio.wait_for(ws.close(code=1013, reason=reason[:100]), 2.0)

    async def _write(self, state: _Client) -> None:
        while not state.closed:
            if not state.queue:
                state.ready.clear()
                await state.ready.wait()
                continue
            kind, message, text, queued = state.queue.popleft()
            if message is not None:
                if not self.allow_message(message):
                    continue
                started = time.perf_counter()
                self.before_send(state.ws, message, started, (started - queued) * 1000)
            try:
                await asyncio.wait_for(state.ws.send(text), self.send_timeout)
            except Exception as error:  # timeout or closed socket
                self._close(state, f"send failed: {error!r}")
                return

    async def remove(self, ws) -> None:
        state = self._clients.pop(ws, None)
        if state is None:
            return
        state.closed = True
        state.queue.clear()
        if state.task is not None:
            state.task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await state.task

    async def aclose(self) -> None:
        for ws in list(self._clients):
            await self.remove(ws)

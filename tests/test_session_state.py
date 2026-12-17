"""Session counters and broadcast sequence."""

import asyncio
import json
from unittest.mock import AsyncMock

from pipeline.session_state import SessionState


def test_defaults_and_new_session_reset():
    state = SessionState()
    assert (
        state.broadcast_sequence,
        state.ws_total_connections,
        state.ws_total_disconnections,
        state.ws_send_failures,
    ) == (0, 0, 0, 0)
    state.broadcast_sequence = 4
    state.ws_total_connections = 3
    state.ws_total_disconnections = 2
    state.ws_send_failures = 1
    assert SessionState() == SessionState(0, 0, 0, 0)


def test_broadcast_sequence_uses_session_state(monkeypatch):
    import dry_run_ab as pipeline

    state = SessionState()
    client = AsyncMock()
    monkeypatch.setattr(pipeline, "_session_state", state)
    monkeypatch.setattr(pipeline, "SESSION_ID", "test-session")
    monkeypatch.setattr(pipeline, "ws_clients", {client})

    async def run():
        await pipeline.broadcast({"type": "notice"})
        await pipeline.broadcast({"type": "notice", "event_id": "custom"})
        await pipeline.broadcast({"type": "notice"})

    asyncio.run(run())
    assert state.broadcast_sequence == 2
    assert [json.loads(call.args[0])["event_id"] for call in client.send.await_args_list] == [
        "test-session:1",
        "custom",
        "test-session:2",
    ]

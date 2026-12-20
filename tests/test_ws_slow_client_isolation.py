"""A stuck display must not stall captions for the other displays (backlog ws-keepalive-resync)."""

import asyncio
import json
import time
from types import SimpleNamespace

import dry_run_ab as pipeline
from pipeline.session_state import SessionState


class FakeClient:
    def __init__(self, hang=False, buffered=0):
        self.hang, self.sent, self.closed = hang, [], None
        self.transport = SimpleNamespace(get_write_buffer_size=lambda: buffered)

    async def send(self, msg):
        if self.hang:
            await asyncio.Event().wait()
        self.sent.append(msg)

    async def close(self, code=1000, reason=""):
        self.closed = (code, reason)


def _setup(monkeypatch, clients, timeout=0.2):
    state = SessionState()
    monkeypatch.setattr(pipeline, "_session_state", state)
    monkeypatch.setattr(pipeline, "SESSION_ID", "t")
    monkeypatch.setattr(pipeline, "ws_clients", set(clients))
    monkeypatch.setattr(pipeline, "WS_SEND_TIMEOUT_S", timeout)
    return state


def test_stuck_client_is_evicted_and_others_are_not_delayed(monkeypatch):
    good1, good2, stuck = FakeClient(), FakeClient(), FakeClient(hang=True)
    state = _setup(monkeypatch, [good1, good2, stuck])

    async def run():
        t0 = time.perf_counter()
        await pipeline.broadcast({"type": "notice"})
        took = time.perf_counter() - t0
        await asyncio.sleep(0.05)  # let the scheduled close run
        return took

    took = asyncio.run(run())
    assert 0.15 <= took < 0.6
    assert good1.sent == good2.sent and len(good1.sent) == 1
    assert json.loads(good1.sent[0])["type"] == "notice"
    assert pipeline.ws_clients == {good1, good2}
    assert state.ws_slow_evictions == 1
    assert stuck.closed == (pipeline.WS_SLOW_CLOSE_CODE, "slow client")
    assert good1.closed is None


def test_client_over_write_buffer_bound_is_evicted_without_waiting(monkeypatch):
    good, full = FakeClient(), FakeClient(buffered=pipeline.WS_WRITE_BUFFER_HIGH_BYTES + 1)
    state = _setup(monkeypatch, [good, full])

    async def run():
        await pipeline.broadcast({"type": "notice"})
        await asyncio.sleep(0.05)

    asyncio.run(run())
    assert full.sent == [] and full.closed is not None
    assert len(good.sent) == 1 and pipeline.ws_clients == {good}
    assert state.ws_slow_evictions == 1


def test_healthy_clients_keep_order_and_bytes(monkeypatch):
    c = FakeClient()
    _setup(monkeypatch, [c])

    async def run():
        for i in range(3):
            await pipeline.broadcast({"type": "notice", "event_id": f"e{i}"})

    asyncio.run(run())
    assert [json.loads(m)["event_id"] for m in c.sent] == ["e0", "e1", "e2"]


def test_keepalive_constants_are_generous():
    assert pipeline.WS_PING_INTERVAL_S == 20 and pipeline.WS_PING_TIMEOUT_S == 60

"""Snapshot, resync and the awaited broadcast with a per-client send timeout."""

import asyncio
import json
from unittest.mock import AsyncMock

from tools.caption_log import CaptionLog


def final(n, session="s"):
    return {"type": "translation", "stage": "complete", "session_id": session, "chunk_id": n, "utterance_id": n}


def preview(n):
    return {"type": "translation", "stage": "partial", "session_id": "s", "chunk_id": n, "utterance_id": n}


class FakeClient:
    def __init__(self, blocked=False):
        self.sent = []
        self.gate = asyncio.Event()
        if not blocked:
            self.gate.set()
        self.close = AsyncMock()

    async def send(self, raw):
        await self.gate.wait()
        self.sent.append(json.loads(raw))


class ScriptedClient(FakeClient):
    """Fake socket whose inbound messages come from a queue; None ends the session."""

    def __init__(self):
        super().__init__()
        self.inbox = asyncio.Queue()

    def __aiter__(self):
        return self

    async def __anext__(self):
        raw = await self.inbox.get()
        if raw is None:
            raise StopAsyncIteration
        return raw


async def settle():
    for _ in range(5):
        await asyncio.sleep(0)


def test_seq_is_monotonic_and_snapshot_holds_finals_and_preview():
    log = CaptionLog(window=3)
    for n in range(1, 6):
        log.stamp(final(n))
    log.stamp(preview(6))
    snapshot = log.snapshot(0, "s")
    assert snapshot["type"] == "snapshot"
    assert [e["chunk_id"] for e in snapshot["events"]] == [3, 4, 5, 6]  # window of 3 finals + preview
    seqs = [e["seq"] for e in snapshot["events"]]
    assert seqs == sorted(seqs) and snapshot["seq"] == 6
    assert snapshot["gap"] is True  # finals 1 and 2 left the window


def test_resync_returns_only_missing_finals():
    log = CaptionLog()
    for n in range(1, 6):
        log.stamp(final(n))
    snapshot = log.snapshot(3, "s")
    assert [e["chunk_id"] for e in snapshot["events"]] == [4, 5]
    assert snapshot["gap"] is False
    assert log.snapshot(5, "s")["events"] == []


def test_final_replaces_its_preview_but_keeps_newer_preview():
    log = CaptionLog()
    log.stamp(preview(1))
    log.stamp(preview(2))  # newest preview wins
    log.stamp(final(1))  # older utterance: newer preview stays
    assert [e["chunk_id"] for e in log.snapshot()["events"]] == [1, 2]
    log.stamp(final(2))
    assert all(e.get("stage") == "complete" for e in log.snapshot()["events"])


def test_client_ahead_of_log_gets_reset_snapshot():
    log = CaptionLog()
    log.stamp(final(1))
    snapshot = log.snapshot(99, "s")
    assert snapshot["reset"] is True and len(snapshot["events"]) == 1


def setup_pipeline(monkeypatch, clients, timeout=0.1):
    import dry_run_ab as d

    monkeypatch.setattr(d, "SESSION_ID", "s")
    monkeypatch.setattr(d, "_health", None)
    monkeypatch.setattr(d, "_caption_log", CaptionLog())
    monkeypatch.setattr(d, "ws_clients", set(clients))
    monkeypatch.setattr(d, "SEND_TIMEOUT_S", timeout)
    return d


def test_slow_client_is_dropped_and_fast_client_still_gets_the_message(monkeypatch):
    slow, fast = FakeClient(blocked=True), FakeClient()
    d = setup_pipeline(monkeypatch, [slow, fast])

    async def run():
        started = asyncio.get_running_loop().time()
        await d.broadcast(final(1))
        assert asyncio.get_running_loop().time() - started < 1.0
        await settle()
        assert [m["chunk_id"] for m in fast.sent] == [1]
        assert d.ws_clients == {fast}
        slow.close.assert_awaited()
        assert slow.close.await_args.kwargs["code"] == 1013
        fast.close.assert_not_awaited()

    asyncio.run(run())


def test_dropped_client_gets_no_partial_state_and_resyncs_to_missed_finals(monkeypatch):
    slow = FakeClient(blocked=True)
    d = setup_pipeline(monkeypatch, [slow])

    async def run():
        await d.broadcast(final(1))
        await d.broadcast(final(2))  # slow is gone: nothing is sent to it
        assert slow.sent == []
        back = FakeClient()  # the display reconnects
        await d._send_snapshot(back, 0)
        assert [e["chunk_id"] for e in back.sent[0]["events"]] == [1, 2]
        again = FakeClient()
        await d._send_snapshot(again, back.sent[0]["events"][0]["seq"])
        assert [e["chunk_id"] for e in again.sent[0]["events"]] == [2]

    asyncio.run(run())


def test_healthy_clients_receive_messages_in_publish_order(monkeypatch):
    clients = [FakeClient(), FakeClient()]
    d = setup_pipeline(monkeypatch, clients)

    async def run():
        for n in range(1, 6):
            await d.broadcast(final(n))
            await d.broadcast(preview(n + 10))
        for client in clients:
            assert [m["chunk_id"] for m in client.sent] == [1, 11, 2, 12, 3, 13, 4, 14, 5, 15]
            assert [m["seq"] for m in client.sent] == list(range(1, 11))

    asyncio.run(run())


def test_old_format_client_still_receives_captions_through_the_server(monkeypatch):
    """A client that never sends resync gets lang_config and captions, extra fields ignored."""
    import dry_run_ab as d

    async def run():
        monkeypatch.setattr(d, "SESSION_ID", "s")
        monkeypatch.setattr(d, "_health", None)
        monkeypatch.setattr(d, "_caption_log", CaptionLog())
        monkeypatch.setattr(d, "ws_clients", set())
        old = ScriptedClient()
        handler = asyncio.create_task(d.ws_handler(old))
        await settle()
        await d.broadcast(final(1, "s"))
        await settle()
        assert [m["type"] for m in old.sent] == ["lang_config", "translation"]
        assert "seq" in old.sent[1]
        await old.inbox.put(None)
        await handler

    asyncio.run(run())


def test_resync_message_sends_snapshot_to_that_client(monkeypatch):
    import dry_run_ab as d

    async def run():
        monkeypatch.setattr(d, "SESSION_ID", "s")
        monkeypatch.setattr(d, "_health", None)
        monkeypatch.setattr(d, "_caption_log", CaptionLog())
        monkeypatch.setattr(d, "ws_clients", set())
        for n in range(1, 4):
            await d.broadcast(final(n, "s"))  # no clients yet: history is still kept
        client = ScriptedClient()
        handler = asyncio.create_task(d.ws_handler(client))
        await settle()
        for raw in (
            json.dumps({"type": "resync", "last_event_id": 1}),
            json.dumps({"type": "resync", "last_event_id": "x"}),
        ):
            await client.inbox.put(raw)
        await settle()
        snaps = [m for m in client.sent if m["type"] == "snapshot"]
        assert [e["chunk_id"] for e in snaps[0]["events"]] == [2, 3]
        assert [e["chunk_id"] for e in snaps[1]["events"]] == [1, 2, 3]  # bad id: full window
        await client.inbox.put(None)
        await handler

    asyncio.run(run())


def test_ping_keepalive_is_on():
    import dry_run_ab as d

    assert d.WS_PING_INTERVAL_S and d.WS_PING_TIMEOUT_S > d.WS_PING_INTERVAL_S

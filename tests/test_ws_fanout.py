"""Snapshot, resync and bounded per-client queues for the caption websocket."""

import asyncio
import json
from unittest.mock import AsyncMock

from tools.ws_fanout import CaptionLog, Fanout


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


def test_slow_client_does_not_delay_fast_client():
    async def run():
        fanout = Fanout(maxsize=8, send_timeout=30)
        slow, fast = FakeClient(blocked=True), FakeClient()
        fanout.add(slow)
        fanout.add(fast)
        for n in range(1, 4):
            fanout.publish(final(n))
        await settle()
        assert [m["chunk_id"] for m in fast.sent] == [1, 2, 3]
        assert slow.sent == []
        await fanout.aclose()

    asyncio.run(run())


def test_full_queue_drops_oldest_preview_never_a_final():
    async def run():
        drops = []
        fanout = Fanout(maxsize=4, send_timeout=30, on_drop=lambda c, k: drops.append(k))
        client = FakeClient(blocked=True)
        fanout.add(client)
        fanout.publish(final(0))  # taken by the writer, which then blocks
        await settle()
        for message in (preview(1), final(2), preview(3), final(4)):
            fanout.publish(message)  # queue now full
        fanout.publish(final(5))  # evicts preview 1
        fanout.publish(final(6))  # evicts preview 3
        assert drops == ["preview", "preview"]
        client.gate.set()
        await settle()
        assert [m["chunk_id"] for m in client.sent] == [0, 2, 4, 5, 6]
        assert all(m["stage"] == "complete" for m in client.sent)
        await fanout.aclose()

    asyncio.run(run())


def test_preview_is_dropped_when_queue_holds_only_finals():
    async def run():
        fanout = Fanout(maxsize=2, send_timeout=30)
        client = FakeClient(blocked=True)
        fanout.add(client)
        fanout.publish(final(0))
        await settle()
        fanout.publish(final(1))
        fanout.publish(final(2))
        fanout.publish(preview(3))  # no preview to evict: new preview is dropped
        client.gate.set()
        await settle()
        assert [m["chunk_id"] for m in client.sent] == [0, 1, 2]
        await fanout.aclose()

    asyncio.run(run())


def test_final_overflow_closes_only_the_slow_client():
    async def run():
        closed = []
        fanout = Fanout(maxsize=2, send_timeout=30, on_close=lambda c, e: closed.append(c))
        slow, fast = FakeClient(blocked=True), FakeClient()
        fanout.add(slow)
        fanout.add(fast)
        for n in range(1, 6):
            fanout.publish(final(n))
            await settle()
        assert closed == [slow]
        slow.close.assert_awaited()
        assert slow.close.await_args.kwargs["code"] == 1013
        fast.close.assert_not_awaited()
        assert [m["chunk_id"] for m in fast.sent] == [1, 2, 3, 4, 5]
        await fanout.aclose()

    asyncio.run(run())


def test_send_timeout_closes_a_stuck_client():
    async def run():
        closed = []
        fanout = Fanout(send_timeout=0.05, on_close=lambda c, e: closed.append(c))
        stuck = FakeClient(blocked=True)
        fanout.add(stuck)
        fanout.publish(final(1))
        await asyncio.sleep(0.2)
        assert closed == [stuck]

    asyncio.run(run())


def test_old_format_client_still_receives_captions_through_the_server(monkeypatch):
    """A client that never sends resync gets lang_config and captions, extra fields ignored."""
    import dry_run_ab as d

    async def run():
        monkeypatch.setattr(d, "SESSION_ID", "s")
        monkeypatch.setattr(d, "_health", None)
        monkeypatch.setattr(d, "_fanout", None)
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
        monkeypatch.setattr(d, "_fanout", None)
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

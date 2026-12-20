import json

import pytest

from evals import display_replay, judge_display


def test_replay_and_metrics(tmp_path):
    partials = [
        {
            "session_id": "s",
            "utterance_id": 7,
            "emitted_at_ms": 1000,
            "captured_start_at_ms": 500,
            "text_en": "hello",
            "text_es": "hola",
        },
        {
            "session_id": "s",
            "utterance_id": 7,
            "emitted_at_ms": 2000,
            "captured_start_at_ms": 500,
            "text_en": "help",
            "text_es": "ayuda",
        },
    ]
    final = {
        "session_id": "s",
        "utterance_id": 7,
        "chunk_id": 3,
        "english": "help",
        "spanish_gemma": "ayuda",
        "speech_end_to_final_ms": 300,
        "timing_stages_ms": {"final_ready": 2500},
    }
    for name, records in (("partials", partials), ("diagnostics", [final])):
        (tmp_path / f"{name}_s.jsonl").write_text("\n".join(map(json.dumps, records)))
    replay = display_replay.load_session("s", tmp_path)
    assert [event.at_ms for event in replay.events] == [0, 1000, 1500]
    assert [event.message["stage"] for event in replay.events] == ["partial", "partial", "complete"]
    metrics = display_replay.metrics(replay)
    assert metrics["time_to_first_partial_ms"]["p50"] == 500
    assert metrics["final_latency_ms"]["p50"] == 300
    assert metrics["partial_stability"] == pytest.approx(0.0)
    assert metrics["flicker_per_s"] == 1


def test_rubric_validation():
    result = {key: {"score": 4, "reason": "clear"} for key in judge_display.CRITERIA}
    judge_display.validate_rubric(result)
    result["line_stability"]["score"] = 6
    with pytest.raises(ValueError):
        judge_display.validate_rubric(result)


def test_order_swap():
    assert judge_display.aggregate_pair("A", "B") == 1
    assert judge_display.aggregate_pair("A", "A") == 0.5
    assert judge_display.aggregate_pair("tie", "B") == 0.75
    with pytest.raises(ValueError):
        judge_display.aggregate_pair("invalid", "B")


def test_calibration_refusal(monkeypatch):
    monkeypatch.setattr(judge_display.judge_calibration, "check_judges", lambda names: ["failed"])
    with pytest.raises(RuntimeError, match="failed"):
        judge_display.require_calibration()


def test_send_order_and_scaled_timing(monkeypatch):
    import asyncio

    replay = display_replay.Replay(
        "s",
        "en",
        [
            display_replay.Event(0, {"stage": "partial"}),
            display_replay.Event(2000, {"stage": "complete"}),
        ],
        [],
    )
    delays = []

    class Clock:
        def time(self):
            return 10

    class Socket:
        def __init__(self):
            self.messages = []

        async def send(self, message):
            self.messages.append(json.loads(message))

    async def sleep(delay):
        delays.append(delay)

    monkeypatch.setattr(display_replay.asyncio, "get_running_loop", lambda: Clock())
    monkeypatch.setattr(display_replay.asyncio, "sleep", sleep)
    socket = Socket()
    asyncio.run(display_replay.send_events(socket, replay, 2))
    assert delays == [0, 1]
    assert [m.get("stage", m.get("type")) for m in socket.messages] == ["lang_config", "partial", "complete"]


def test_compare_blinds_and_swaps(tmp_path, monkeypatch):
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    (first / "00000.png").write_bytes(b"first")
    (second / "00000.png").write_bytes(b"second")
    calls = []

    def complete(model, prompt, schema, *, add_dirs, cache_salt):
        root = add_dirs[0]
        calls.append(((root / "A/00000.png").read_bytes(), (root / "B/00000.png").read_bytes(), cache_salt))
        return {"verdict": "A" if len(calls) == 1 else "B", "reason": "clearer"}

    monkeypatch.setattr(judge_display.llm, "complete_json", complete)
    result = judge_display.compare(first, second, "hydrogen")
    assert [(a, b) for a, b, _ in calls] == [(b"first", b"second"), (b"second", b"first")]
    assert calls[0][2] != calls[1][2]
    assert result["first_win_rate"] == 1


def test_capture_with_mock_browser(tmp_path, monkeypatch):
    import asyncio
    import sys
    import types

    calls = {}

    class Socket:
        async def send(self, data):
            calls.setdefault("messages", []).append(json.loads(data))

        async def wait_closed(self):
            pass

    class Server:
        sockets = [types.SimpleNamespace(getsockname=lambda: ("127.0.0.1", 12345))]

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

    def serve(handler, host, port):
        calls["handler"] = handler
        return Server()

    class Page:
        async def goto(self, url):
            calls["url"] = url
            await calls["handler"](Socket())

        async def screenshot(self, path):
            Path(path).write_bytes(b"png")

    class Browser:
        async def new_page(self, **kwargs):
            calls["viewport"] = kwargs["viewport"]
            return Page()

        async def close(self):
            pass

    class Playwright:
        chromium = types.SimpleNamespace(launch=lambda: launch())

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

    async def launch():
        return Browser()

    from pathlib import Path

    class HttpServer:
        server_port = 8080

        def __init__(self, *args):
            pass

        def serve_forever(self):
            pass

        def shutdown(self):
            pass

        def server_close(self):
            pass

    monkeypatch.setattr(judge_display.http.server, "ThreadingHTTPServer", HttpServer)
    monkeypatch.setitem(sys.modules, "playwright", types.ModuleType("playwright"))
    monkeypatch.setitem(sys.modules, "playwright.async_api", types.SimpleNamespace(async_playwright=Playwright))
    monkeypatch.setitem(sys.modules, "websockets.asyncio.server", types.SimpleNamespace(serve=serve))
    replay = display_replay.Replay("s", "en", [display_replay.Event(0, {"stage": "partial"})], [])
    asyncio.run(judge_display.capture(replay, "phone", tmp_path / "images"))
    assert calls["viewport"] == {"width": 390, "height": 844}
    assert "mobile_display.html" in calls["url"]
    assert (tmp_path / "images/00000.png").is_file()


def test_capture_only_skips_calibration_and_judges(tmp_path, monkeypatch):
    replay = display_replay.Replay("s", "en", [display_replay.Event(0, {"stage": "partial"})], [])
    monkeypatch.setattr(judge_display.display_replay, "load_session", lambda session, directory: replay)

    def refuse(*args, **kwargs):
        raise AssertionError("must not be called")

    monkeypatch.setattr(judge_display, "require_calibration", refuse)
    monkeypatch.setattr(judge_display, "judge", refuse)
    monkeypatch.setattr(judge_display, "compare", refuse)
    monkeypatch.setattr(judge_display.llm, "complete_json", refuse)

    async def fake_capture(replay, display, output, *, config=None, speed=1, interval=1, info=None):
        output.mkdir(parents=True)
        (output / "00000.png").write_bytes(b"png")
        (output / "00001.png").write_bytes(b"png2")
        if info is not None:
            info["chromium_version"] = "999.0"

    monkeypatch.setattr(judge_display, "capture", fake_capture)
    out = tmp_path / "out"
    code = judge_display.main(
        ["--session", "s", "--display", "audience", "--out", str(out), "--capture-only", "--speed", "50"]
    )
    assert code == 0
    manifest = json.loads((out / "capture_manifest.json").read_text())
    assert manifest["session"] == "s"
    assert manifest["display"] == "audience"
    assert manifest["speed"] == 50
    assert manifest["image_count"] == 2
    assert manifest["images_sha256"] == judge_display._hash_images(out / "primary")
    assert manifest["chromium_version"] == "999.0"
    assert "playwright_version" in manifest
    assert not (out / "report.json").exists()


def test_capture_only_manifest_keeps_primary_and_comparison_apart(tmp_path, monkeypatch):
    replay = display_replay.Replay("s", "en", [display_replay.Event(0, {"stage": "partial"})], [])
    monkeypatch.setattr(judge_display.display_replay, "load_session", lambda session, directory: replay)

    async def fake_capture(replay, display, output, *, config=None, speed=1, interval=1, info=None):
        output.mkdir(parents=True)
        (output / "00000.png").write_bytes(b"png" if config is None else b"other")

    monkeypatch.setattr(judge_display, "capture", fake_capture)
    cfg = tmp_path / "cmp.json"
    cfg.write_text(json.dumps({"page": "mobile_display.html", "query": {"stable": "1"}}))
    out = tmp_path / "out"
    argv = ["--session", "s", "--display", "audience", "--out", str(out), "--capture-only", "--compare", str(cfg)]
    assert judge_display.main(argv) == 0
    m = json.loads((out / "capture_manifest.json").read_text())
    assert m["page"] == judge_display.PAGES["audience"] and m["query"] == {}
    assert m["comparison"] == {"page": "mobile_display.html", "query": {"stable": "1"}}

"""Soak fault tooling: FAULTS parser, ws client logger, faults section of the report, soak_replay.sh wiring.

No GPU, no model, no llama-server. The ws test starts a local websockets server on an ephemeral port.
"""

from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest

from tools import soak_faults as sf
from tools import soak_report as sr

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "cuda" / "soak_replay.sh"
T0 = 1_800_000_000.0


# --- FAULTS parser ---------------------------------------------------------------------------------


def test_parse_empty_is_no_faults():
    assert sf.parse_faults("") == {"llama_kills": [], "ws_clients": None}
    assert sf.shell_lines(sf.parse_faults("")) == []


def test_parse_full_spec():
    p = sf.parse_faults("llama_kill@30:20;ws_clients=3,slow,drop@60:30")
    assert p["llama_kills"] == [{"minute": 30.0, "restart_after_s": 20.0}]
    assert p["ws_clients"] == {
        "n": 3,
        "slow": True,
        "stall": False,
        "drop": {"minute": 60.0, "seconds": 30.0, "scope": "all"},
    }
    assert sf.shell_lines(p) == ["llama_kill 30 20", "ws_clients 3 1 60:30 all 0"]


def test_parse_drop1_and_two_kills_sorted():
    p = sf.parse_faults("llama_kill@90:5;llama_kill@10.5:20;ws_clients=2,drop1@5:1")
    assert [k["minute"] for k in p["llama_kills"]] == [10.5, 90.0]
    assert p["ws_clients"]["drop"]["scope"] == "first" and p["ws_clients"]["slow"] is False
    assert sf.shell_lines(p)[0] == "llama_kill 10.5 20"


@pytest.mark.parametrize(
    "bad", ["llama_kill@30", "llama_kill@x:2", "nope", "ws_clients=0", "ws_clients=2,fast", "ws_clients=1;ws_clients=2"]
)
def test_parse_rejects_bad_specs(bad):
    with pytest.raises(ValueError):
        sf.parse_faults(bad)


def test_cli_exit_codes():
    ok = subprocess.run(
        [sys.executable, str(ROOT / "tools/soak_faults.py"), "llama_kill@1:2"], capture_output=True, text=True
    )
    assert ok.returncode == 0 and ok.stdout.strip() == "llama_kill 1 2"
    bad = subprocess.run([sys.executable, str(ROOT / "tools/soak_faults.py"), "zzz"], capture_output=True, text=True)
    assert bad.returncode == 2 and "FAULTS error" in bad.stderr


# --- ws clients ------------------------------------------------------------------------------------
# tests/conftest.py replaces `websockets` with a mock, so these tests run in a subprocess.


def _run_py(code: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", code, *args], cwd=ROOT, capture_output=True, text=True, timeout=60)


def _need_websockets():
    if _run_py("import websockets").returncode != 0:
        pytest.skip("websockets not installed in this interpreter")


_SERVER_SCENARIO = """
import asyncio, json, sys, time, websockets
from tools import soak_ws_clients as wc

async def main(out):
    async def handler(ws, path=None):
        await ws.send(json.dumps({"type": "lang_config"}))
        for i in range(3):
            await ws.send(json.dumps({"type": "translation", "event_id": f"s:{i}", "chunk_id": i, "stage": "complete"}))
            await asyncio.sleep(0.05)
        await asyncio.sleep(10)
    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        args = wc.build_parser().parse_args(["--out", out, "--port", str(port), "--clients", "2",
            "--slow-client", "0.01", "--drop-at", "0.01:0.3", "--reconnect-backoff", "0.1",
            "--duration", "2.5", "--t0", str(time.time())])
        await wc.run_clients(args)
asyncio.run(main(sys.argv[1]))
"""

_NO_SERVER_SCENARIO = """
import asyncio, sys
from tools import soak_ws_clients as wc
args = wc.build_parser().parse_args(["--out", sys.argv[1], "--port", "1", "--reconnect-backoff", "0.05", "--duration", "0.4"])
asyncio.run(wc.run_clients(args))
"""


def test_ws_clients_log_messages_and_reconnect(tmp_path):
    _need_websockets()
    r = _run_py(_SERVER_SCENARIO, str(tmp_path))
    assert r.returncode == 0, r.stderr
    files = sorted((tmp_path / "ws_clients").glob("client_*.jsonl"))
    assert [f.name for f in files] == ["client_0.jsonl", "client_1.jsonl"]
    for f in files:
        recs = [json.loads(x) for x in f.read_text().splitlines()]
        assert all("epoch" in r for r in recs)
        assert recs[0]["ev"] == "start"
        assert sum(r["ev"] == "connect" for r in recs) >= 2  # dropped once, reconnected
        assert any(r["ev"] == "msg" and r.get("event_id") == "s:2" for r in recs)
        assert recs[-1]["ev"] == "stop"
    assert json.loads(files[1].read_text().splitlines()[0])["slow_s"] == 0.01
    assert json.loads(files[0].read_text().splitlines()[0])["slow_s"] == 0.0


def test_ws_clients_retry_until_server_up_and_stop(tmp_path):
    _need_websockets()
    r = _run_py(_NO_SERVER_SCENARIO, str(tmp_path))
    assert r.returncode == 0, r.stderr
    recs = [json.loads(x) for x in (tmp_path / "ws_clients/client_0.jsonl").read_text().splitlines()]
    assert sum(r["ev"] == "connect_fail" for r in recs) >= 2 and recs[-1]["ev"] == "stop"


def test_ws_clients_stop_on_sigterm(tmp_path):
    _need_websockets()
    import signal
    import time

    p = subprocess.Popen(
        [
            sys.executable,
            str(ROOT / "tools/soak_ws_clients.py"),
            "--out",
            str(tmp_path),
            "--port",
            "1",
            "--reconnect-backoff",
            "0.05",
        ],
        cwd=ROOT,
    )
    time.sleep(1.0)
    p.send_signal(signal.SIGTERM)
    assert p.wait(timeout=10) == 0
    last = (tmp_path / "ws_clients/client_0.jsonl").read_text().splitlines()[-1]
    assert json.loads(last)["ev"] == "stop"


# --- report ----------------------------------------------------------------------------------------

COLS = ["chunk_id", "timestamp", "english", "spanish_a", "e2e_latency_ms"]


def _row(cid, sec, es, lat="500"):
    return {
        "chunk_id": str(cid),
        "timestamp": datetime.fromtimestamp(T0 + sec).isoformat(),
        "english": "hi",
        "spanish_a": es,
        "e2e_latency_ms": lat,
    }


def _events(path, evs):
    path.write_text("".join(json.dumps(e) + "\n" for e in evs))


def test_llama_kill_recovery_numbers():
    rows = [
        _row(1, 10, "hola"),
        _row(2, 100, "hola"),
        _row(4, 105, "(llama-server error: <urlopen error [Errno 111]>)", "0"),  # chunk 3 absent (exception path)
        _row(5, 110, ""),
        _row(6, 118, "(no response from llama-server)"),
        _row(7, 140, "ya"),
        _row(8, 150, "ok"),
    ]
    events = [
        {"event": "kill", "n": 1, "epoch": T0 + 101, "pid": 42},
        {"event": "restart", "n": 1, "epoch": T0 + 111},
        {"event": "ready", "n": 1, "epoch": T0 + 125, "pipeline_alive": True},
    ]
    f = sr.llama_kill_stats(events, rows)
    assert len(f) == 1
    k = f[0]
    assert k["down_s"] == 24.0 and k["restart_to_ready_s"] == 14.0
    assert abs(k["recovery_s"] - 15.0) < 1e-6  # ready at 125, first translated final at 140
    assert k["finals_in_gap"] == {"total": 3, "english_only": 1, "marked_error": 0, "error_text": 2, "translated": 0}
    assert k["chunk_ids_absent"] == [
        3
    ]  # last row before the kill is 2, first translated after ready is 7; 3 has no row
    assert k["pipeline_alive_at_ready"] is True


def test_absent_chunk_ids_between_last_before_and_first_after():
    rows = [_row(1, 10, "a"), _row(2, 100, "b"), _row(5, 140, "c")]
    events = [
        {"event": "kill", "n": 1, "epoch": T0 + 101},
        {"event": "ready", "n": 1, "epoch": T0 + 125, "pipeline_alive": False},
    ]
    k = sr.llama_kill_stats(events, rows)[0]
    assert k["chunk_ids_absent"] == [3, 4]
    assert k["pipeline_alive_at_ready"] is False
    assert k["recovery_s"] == 15.0


def test_no_recovery_when_no_translated_final():
    rows = [_row(1, 10, "a"), _row(2, 130, "")]
    events = [{"event": "kill", "n": 1, "epoch": T0 + 101}, {"event": "ready", "n": 1, "epoch": T0 + 125}]
    k = sr.llama_kill_stats(events, rows)[0]
    assert k["recovery_s"] is None and k["finals_in_gap"]["total"] == 1


def _client(path, slow_s, msgs, extra=()):
    recs = [{"ev": "start", "slow_s": slow_s, "epoch": T0}, *list(extra)]
    recs += [{"ev": "connect", "epoch": T0 + 1}]
    recs += [{"ev": "msg", "epoch": T0 + t, "event_id": e, "type": "translation"} for e, t in msgs]
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))


def test_ws_client_stats_and_slow_lag(tmp_path):
    d = tmp_path / "ws_clients"
    d.mkdir()
    _client(
        d / "client_0.jsonl",
        0.0,
        [("e1", 10), ("e2", 12), ("e3", 40)],
        extra=[{"ev": "disconnect", "epoch": T0 + 2}, {"ev": "connect", "epoch": T0 + 3}],
    )
    _client(d / "client_1.jsonl", 0.0, [("e1", 10.5), ("e2", 12.5), ("e3", 40.5)])
    _client(d / "client_2.jsonl", 2.0, [("e1", 11), ("e2", 15)])
    s = sr.ws_client_stats(d)
    c = {x["client"]: x for x in s["clients"]}
    assert c["client_0"]["messages"] == 3 and c["client_0"]["max_gap_s"] == 28.0
    assert c["client_0"]["reconnects"] == 1 and c["client_1"]["reconnects"] == 0
    lag = s["slow_lag"]
    assert lag["client"] == "client_2" and lag["n_matched"] == 2 and lag["n_unmatched"] == 1
    assert lag["max_s"] == 3.0 and lag["mean_s"] == 2.0  # (1.0 + 3.0) / 2 against the earliest receive


def _full_out(tmp_path, with_faults):
    out = tmp_path / "soak"
    (out / "metrics").mkdir(parents=True)
    with open(out / "samples.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["epoch", "py_rss_kib", "llama_rss_kib", "gpu_used_mib", "gpu_py_mib", "gpu_llama_mib", "threads", "fds"]
        )
        for m in range(5):
            w.writerow([T0 + m * 60, 1024, 1024, 5000, 1, 1, 20, 30])
    with open(out / "metrics" / "ab_metrics_x.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows([_row(1, 10, "a"), _row(2, 200, "b")])
    if with_faults:
        _events(
            out / "faults.jsonl",
            [
                {"event": "kill", "n": 1, "epoch": T0 + 100},
                {"event": "ready", "n": 1, "epoch": T0 + 150, "pipeline_alive": True},
            ],
        )
    return out


def test_no_fault_report_unchanged_without_files(tmp_path):
    out = _full_out(tmp_path, with_faults=False)
    assert sr.main([str(out)]) == 0
    rep = json.loads((out / "report.json").read_text())
    assert "faults" not in rep
    assert "Faults" not in (out / "report.md").read_text()


def test_fault_report_section_when_files_exist(tmp_path):
    out = _full_out(tmp_path, with_faults=True)
    assert sr.main([str(out)]) == 0
    rep = json.loads((out / "report.json").read_text())
    assert rep["faults"]["llama_kills"][0]["recovery_s"] == 50.0
    md = (out / "report.md").read_text()
    assert "## Faults" in md and "recovery" in md
    assert not re.search(r"\b(pass|fail)(ed)?\b", md.split("## Faults")[1].lower())


# --- soak_replay.sh wiring -------------------------------------------------------------------------


def test_script_has_faults_wiring_and_valid_syntax():
    assert subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True).returncode == 0
    text = SCRIPT.read_text()
    assert "FAULTS" in text and "soak_faults.py" in text and "soak_ws_clients.py" in text and "faults.jsonl" in text
    h = subprocess.run(["bash", str(SCRIPT), "--help"], capture_output=True, text=True).stdout
    assert "FAULTS" in h and "llama_kill@" in h


def test_faults_empty_leaves_commands_unchanged():
    """The llama-server and replay command lines stay verbatim; every FAULTS step sits behind a FAULTS test."""
    text = SCRIPT.read_text()
    assert (
        'MODEL_DIR="$MODELS_DIR" LLAMA_DIR="$LLAMA_DIR" ./start_server.sh --no-draft --port "$PORT" \\\n'
        '    > "$OUT/replay/llama_server.log" 2>&1 &'
    ) in text
    assert '--telemetry --telemetry-interval "$TELEMETRY_INTERVAL" > "$OUT/replay/replay_$LANG_CODE.log" 2>&1 &' in text
    assert 'sampler > "$OUT/samples.csv" &' in text
    # With FAULTS empty no fault process starts: the starters are only called inside `if [ -n "$FAULTS" ]`.
    guarded = text.split('if [ -n "$FAULTS" ]; then', 1)[1]
    assert "start_faults" in guarded
    assert text.count("start_faults") == 2  # one definition, one call inside the guard
    assert re.search(r'\[ -n "\$FAULTS" \] && LLAMA_PID=', text)  # sampler re-reads the pid only with FAULTS


def test_faults_bad_spec_exits_before_any_output(tmp_path):
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"x")
    env = {
        **os.environ,
        "SOAK_AUDIO": str(wav),
        "OUT": str(tmp_path / "o"),
        "FAULTS": "bogus",
        "PYTHON": sys.executable,
    }
    r = subprocess.run(["bash", str(SCRIPT)], capture_output=True, text=True, env=env)
    assert r.returncode == 1 and "FAULTS error" in r.stderr
    assert not (tmp_path / "o").exists()


def test_parse_ws_clients_stall():
    p = sf.parse_faults("ws_clients=3,slow,stall")
    assert p["ws_clients"]["stall"] is True and p["ws_clients"]["slow"] is True
    assert sf.shell_lines(p) == ["ws_clients 3 1 - all 1"]
    assert sf.shell_lines(sf.parse_faults("ws_clients=2")) == ["ws_clients 2 0 - all 0"]


def test_ws_stall_client_never_reads_and_logs_disconnect(tmp_path):
    _need_websockets()
    scenario = """
import asyncio, sys, time, websockets
from tools import soak_ws_clients as wc

async def main(out):
    async def handler(ws, path=None):
        try:
            await ws.send("x" * 100)
            await asyncio.sleep(0.2)
            await ws.close(code=1013, reason="slow client")
        except websockets.ConnectionClosed:
            pass
    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        args = wc.build_parser().parse_args(["--out", out, "--port", str(port), "--clients", "2",
            "--stall-client", "--reconnect-backoff", "5", "--duration", "1.5"])
        await wc.run_clients(args)
asyncio.run(main(sys.argv[1]))
"""
    r = _run_py(scenario, str(tmp_path))
    assert r.returncode == 0, r.stderr
    recs0 = [json.loads(x) for x in (tmp_path / "ws_clients/client_0.jsonl").read_text().splitlines()]
    recs1 = [json.loads(x) for x in (tmp_path / "ws_clients/client_1.jsonl").read_text().splitlines()]
    assert recs1[0]["stall"] is True and recs0[0]["stall"] is False
    assert not any(x["ev"] == "msg" for x in recs1)
    assert any(x["ev"] == "msg" for x in recs0)
    assert any(x["ev"] == "disconnect" and x["code"] == 1013 for x in recs1)


def test_ws_report_shows_stalled_client_and_close_code(tmp_path):
    d = tmp_path / "ws_clients"
    d.mkdir()
    _client(d / "client_0.jsonl", 0.0, [("e1", 10)])
    recs = [
        {"ev": "start", "slow_s": 0.0, "stall": True, "epoch": T0},
        {"ev": "connect", "epoch": T0 + 1},
        {"ev": "disconnect", "code": 1013, "epoch": T0 + 9},
    ]
    (d / "client_1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    s = sr.ws_client_stats(d)
    c = {x["client"]: x for x in s["clients"]}
    assert c["client_1"]["stall"] is True and c["client_1"]["close_codes"] == [1013]
    md = "\n".join(sr.render_faults_md({"ws": s}))
    assert "stall" in md and "1013" in md


# --- caption fields per display message ------------------------------------------------------------


def test_ws_client_logs_caption_fields_for_translation_only():
    pytest.importorskip("websockets")
    from tools import soak_ws_clients as wc

    rec = wc.caption_fields(
        {"type": "translation", "stage": "complete", "english": "hello there", "spanish_a": "(llama-server error: x)"}
    )
    assert rec == {
        "en_len": 11,
        "es_len": 23,
        "es_empty": False,
        "translation_error": None,
        "es_head": "(llama-server error: x)",
    }
    err = wc.caption_fields(
        {"type": "translation", "english": "hi", "spanish_a": "", "translation_error": "llama_down"}
    )
    assert err["es_empty"] is True and err["es_len"] == 0 and err["translation_error"] == "llama_down"
    assert wc.caption_fields({"type": "lang_config"}) == {}
    assert len(wc.caption_fields({"type": "translation", "english": "a", "spanish_a": "x" * 99})["es_head"]) == 24


def _cap(t, cid, stage, es, err=None):
    return {
        "ev": "msg", "epoch": T0 + t, "type": "translation", "chunk_id": cid, "stage": stage, "event_id": f"s:{cid}:{stage}:{t}",
        "en_len": 2, "es_len": len(es), "es_empty": es == "", "translation_error": err, "es_head": es[:24],
    }  # fmt: skip


def _kill_events():
    return [{"event": "kill", "n": 1, "epoch": T0 + 100}, {"event": "ready", "n": 1, "epoch": T0 + 125}]


def test_kill_gap_caption_counts_and_stale_preview(tmp_path):
    d = tmp_path / "ws_clients"
    d.mkdir()
    recs = [{"ev": "start", "slow_s": 0.0, "epoch": T0}]
    recs += [
        _cap(90, 1, "complete", "hola"),  # before the kill: not counted
        _cap(105, 2, "complete", "", "llama_down"),
        _cap(106, 2, "partial", "hol"),  # preview after its final: stale
        _cap(110, 3, "complete", "(llama-server error: boom)"),
        _cap(112, 4, "complete", ""),
        _cap(130, 5, "complete", "ya"),  # after ready: not counted
    ]
    (d / "client_0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (d / "client_1.jsonl").write_text(json.dumps({"ev": "start", "slow_s": 2.0, "epoch": T0}) + "\n")
    k = sr.llama_kill_stats(_kill_events(), [], d)[0]["client_captions"]
    assert k == {
        "client": "client_0", "finals": 3, "es_empty": 2, "translation_error": 1, "es_paren": 1, "stale_preview_chunks": [2],
    }  # fmt: skip


def test_kill_gap_caption_not_recorded_for_old_logs(tmp_path):
    d = tmp_path / "ws_clients"
    d.mkdir()
    _client(d / "client_0.jsonl", 0.0, [("e1", 110)])
    assert sr.llama_kill_stats(_kill_events(), [], d)[0]["client_captions"] is None
    assert sr.llama_kill_stats(_kill_events(), [])[0]["client_captions"] is None
    md = "\n".join(
        sr.render_faults_md(
            {"llama_kills": sr.llama_kill_stats(_kill_events(), [], d), "translation_error_log_lines": 0}
        )
    )
    assert "not recorded" in md


def test_error_marker_is_its_own_class_not_error_text():
    rows = [
        _row(1, 10, "hola"),
        _row(2, 100, "hola"),
        {**_row(3, 105, ""), "finish_reason_a": "translation_error"},
        _row(4, 108, ""),
        _row(5, 140, "ya"),
    ]
    events = [
        {"event": "kill", "n": 1, "epoch": T0 + 101},
        {"event": "ready", "n": 1, "epoch": T0 + 125, "pipeline_alive": True},
    ]
    k = sr.llama_kill_stats(events, rows)[0]
    # a marked failure shows English only on screen: it is not error text on the caption
    assert k["finals_in_gap"] == {
        "total": 2,
        "english_only": 1,
        "marked_error": 1,
        "error_text": 0,
        "translated": 0,
    }

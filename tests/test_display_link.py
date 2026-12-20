"""Display reconnect helper: backoff, resync, dedupe, offline marker, wake lock."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = ("audience", "ab", "church", "mobile")


def run_node(body):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is needed to execute the browser helper")
    script = (
        "const fs=require('fs'),vm=require('vm'),assert=require('assert');"
        "const ctx={window:{},URL,URLSearchParams,setTimeout:(f,ms)=>{ctx.timers.push(ms)},timers:[],JSON,Math};"
        "vm.createContext(ctx);vm.runInContext(fs.readFileSync('displays/display_connection.js','utf8'),ctx);"
        "const C=ctx.window.StarkDisplayConnection;" + body
    )
    result = subprocess.run([node, "-e", script], cwd=ROOT, check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_backoff_grows_is_capped_and_jittered():
    run_node("""
const low = () => 0, high = () => 1;
assert.strictEqual(C.backoffDelay(0, high), 1000);
assert.strictEqual(C.backoffDelay(0, low), 500);
assert.strictEqual(C.backoffDelay(3, high), 8000);
assert.strictEqual(C.backoffDelay(50, high), 15000);
assert(C.backoffDelay(50, low) >= 7500);
""")


def test_duplicate_seq_is_dropped_and_snapshot_unfolds_in_order():
    run_node("""
const link = C.link({});
const seen = [];
const take = m => seen.push(m.seq || m.type);
link.accept({type: 'lang_config', session_id: 's'}, take);
link.accept({type: 'translation', seq: 1}, take);
link.accept({type: 'translation', seq: 2}, take);
link.accept({type: 'snapshot', events: [{type: 'translation', seq: 2}, {type: 'translation', seq: 3}, {type: 'translation', seq: 4}]}, take);
link.accept({type: 'translation', seq: 4}, take);
link.accept({type: 'music_hold', active: true}, take);  // no seq: always delivered
assert.deepStrictEqual(seen, ['lang_config', 1, 2, 3, 4, 'music_hold']);
// A new session restarts the counter.
link.accept({type: 'lang_config', session_id: 'other'}, take);
link.accept({type: 'translation', seq: 1}, take);
assert.strictEqual(seen[seen.length - 1], 1);
""")


def test_open_sends_resync_with_last_seq_and_close_schedules_backoff():
    run_node("""
const link = C.link({setTimeout: () => {}});
const shown = [];
link.accept({type: 'translation', seq: 7}, m => shown.push(m));
const sent = [], got = [];
const ws = {onmessage: e => { try { got.push(JSON.parse(e.data)); } catch (_) {} }, send: t => sent.push(JSON.parse(t))};
link.opened(ws);
assert.deepStrictEqual(sent, [{type: 'resync', last_event_id: 7}]);
ws.onmessage({data: JSON.stringify({type: 'snapshot', events: []})});
ws.onmessage({data: JSON.stringify({type: 'translation', seq: 7})});  // duplicate
ws.onmessage({data: JSON.stringify({type: 'translation', seq: 8})});
ws.onmessage({data: 'not json'});  // passed through, never throws
assert.deepStrictEqual(got.map(m => m.seq), [8]);
link.state.attempt = 2;
link.closed(() => {});
assert(ctx.timers.length === 1 && ctx.timers[0] >= 2000 && ctx.timers[0] <= 4000);
assert.strictEqual(link.state.attempt, 3);
link.opened(ws);
assert.strictEqual(link.state.attempt, 0);
""")


def test_live_event_before_snapshot_does_not_hide_missed_finals():
    run_node("""
const link = C.link({});
link.accept({type: 'translation', seq: 10}, () => {});
const got = [], sent = [];
const ws = {onmessage: e => got.push(JSON.parse(e.data).seq), send: t => sent.push(t)};
link.opened(ws);
const msg = seq => ws.onmessage({data: JSON.stringify({type: 'translation', seq})});
msg(15);  // live event arrives first
assert.deepStrictEqual(got, []);
ws.onmessage({data: JSON.stringify({type: 'lang_config', session_id: ''})});  // no seq: passes
ws.onmessage({data: JSON.stringify({type: 'snapshot', events: [11, 12, 13, 14, 15].map(seq => ({type: 'translation', seq}))})});
msg(16);  // after the snapshot: normal delivery
assert.deepStrictEqual(got.filter(x => x), [11, 12, 13, 14, 15, 16]);
""")


def test_buffered_events_are_released_when_no_snapshot_arrives():
    run_node("""
const timers = [];
const link = C.link({setTimeout: (fn, ms) => timers.push({fn, ms})});
const got = [];
const ws = {onmessage: e => got.push(JSON.parse(e.data).seq), send: () => {}};
link.opened(ws);
ws.onmessage({data: JSON.stringify({type: 'translation', seq: 1})});
ws.onmessage({data: JSON.stringify({type: 'translation', seq: 2})});
assert.deepStrictEqual(got, []);
assert.strictEqual(timers[0].ms, 3000);
timers[0].fn();
assert.deepStrictEqual(got, [1, 2]);
ws.onmessage({data: JSON.stringify({type: 'translation', seq: 3})});
assert.deepStrictEqual(got, [1, 2, 3]);
""")


def test_without_resync_pending_events_are_delivered_at_once():
    run_node("""
const link = C.link({});
const got = [];
link.accept({type: 'translation', seq: 1}, m => got.push(m.seq));
link.accept({type: 'translation', seq: 2}, m => got.push(m.seq));
assert.deepStrictEqual(got, [1, 2]);
assert.strictEqual(link.state.resync, null);
""")


def test_offline_marker_and_wake_lock_follow_visibility():
    run_node("""
const listeners = {}, requests = [];
const el = () => ({style: {}, setAttribute() {}, textContent: ''});
const doc = {body: {appendChild() {}}, createElement: el, visibilityState: 'visible',
  addEventListener: (n, f) => { listeners[n] = f; }};
const nav = {wakeLock: {request: kind => { requests.push(kind); return Promise.resolve({released: true}); }}};
const link = C.link({document: doc, navigator: nav, wakeLock: true});
link.closed(() => {});
assert.strictEqual(link.state.marker.style.display, 'block');
link.opened({onmessage() {}, send() {}});
assert.strictEqual(link.state.marker.style.display, 'none');
assert.strictEqual(requests.length, 1);
Promise.resolve().then(() => { listeners.visibilitychange(); assert.strictEqual(requests.length, 2); });
// Unsupported browsers and wakeLock:false do nothing.
C.link({document: {...doc, addEventListener() {}}, navigator: {}, wakeLock: true});
C.link({document: {...doc, addEventListener() {}}, navigator: nav, wakeLock: false});
assert.strictEqual(requests.length, 1);
""")


@pytest.mark.parametrize("page", [*PAGES, "obs_overlay"])
def test_every_display_uses_the_link(page):
    name = page if page == "obs_overlay" else f"{page}_display"
    html = (ROOT / "displays" / f"{name}.html").read_text()
    assert "StarkDisplayConnection.link(" in html
    assert "link.opened(ws)" in html and "link.closed(connect)" in html
    assert "RECONNECT_MS" not in html

# displays/ — Browser Displays, WebSocket Protocol, Operator SPA

> Reference guide for `displays/`, moved here from `displays/CLAUDE.md` on 2026-10-04.
> Rules: [`displays/AGENTS.md`](../../displays/AGENTS.md). Protocol statements come from `dry_run_ab.py`
> (`broadcast()`, `_session_provenance()`, `stream_token_broadcaster()`), `tools/pipeline_timing.py`
> and the display JS. Integration and release state:
> [`docs/mac_implementation_status.md`](../mac_implementation_status.md).

Static HTML/JS served by `tools/display_server.py` on the pipeline's HTTP port (`--http-port 8080`;
it serves only the public audience display bundle, never the application directory) with captions
pushed over WebSocket (`--ws-port 8765`; TTS audio on `settings.tts.audio_ws_port`, default 8766).
The operator control plane is a separate FastAPI app on port 9000 (`run_operator.sh` /
`stark-translate operator`) that serves [`operator/`](../../displays/operator/) and proxies session control over
`/ws/control`.

## Files

| File | Purpose |
|------|---------|
| `audience_display.html` | Projector: source/target side by side, fading history, fullscreen, QR overlay, `music_hold` banner, speaker labels |
| `ab_display.html` | Operator comparison: A (Gemma finals) / Marian partial / B (A/B mode) with latency stats |
| `mobile_display.html` | Phone/tablet: responsive, model toggle, target-only mode |
| `church_display.html` | Simplified church layout |
| `obs_overlay.html` | Transparent overlay for OBS Studio |
| `display_connection.js` | Shared connection settings: `?port=` override, direct/replay/HTTPS host resolution, session guard that clears history when `lang_config.session_id` changes, and `link()` (reconnect backoff, resync, `seq` dedupe, offline marker, wake lock) |
| `caption_telemetry.js` | Wraps the socket handler; after a double animation frame, and only when the handler mutated the DOM in a visible tab, sends `caption_rendered` with `event_id`, `receive_to_render_ms`, `visible` and the `stage` |
| `operator/` | Control-plane SPA: `index.html`, `app.js`, `style.css`, `review.js` (live/post-session Review), `widgets/captions.js`, `widgets/qr.js`, `widgets/sparkline.js` ([`operator/README.md`](../../displays/operator/README.md)) |

## Connection

Displays resolve the WebSocket host from the page location (same LAN host, port 8765 unless
`?port=` is given) and reconnect automatically (see Keepalive, resync and slow clients). On connect the server sends `lang_config`; a new
`session_id` in that message resets the caption history so chunk ids from a previous session
cannot collide with the new one.

## Message types (server → display)

| `type` | When | Key fields |
|--------|------|------------|
| `lang_config` | On connect and on language flip | `session_id`, `source_lang`, `target_lang`, `source_label`, `target_label` |
| `translation` (`stage: "partial"`) | Every ~0.6 s of new speech | `chunk_id` (utterance id), `english`, `spanish_a` (Marian), `spanish_b: null`, `stt_latency_ms`, `latency_a_ms`, `marian_pt_ms`, `timing_schema_version: 2`, sample bounds |
| `utterance_discarded` | A provisional utterance is abandoned | `session_id`, `utterance_id`, `reason`; remove only its partial and suppress late matching partials, never a final or final stream |
| `translation_start` | Final STT done, translation starting | `chunk_id`, `utterance_id`, `english`, `stage: "final"`, `stt_latency_ms`, `stt_confidence` |
| `translation_stream` | Token batches while a final translation streams — MLX (first batch at token 1, then every 3 tokens; `STARK_STREAM_FIRST_TOKEN_BATCH_SIZE`) and the CUDA streaming engine (`settings.cuda.streaming_batch_size`) | `chunk_id`, `partial_spanish_a`, `tokens_so_far`; the first batch per chunk carries `event_id = <session_id>:stream:<chunk_id>` |
| `translation` (`stage: "complete"`) | Final ready | `chunk_id`, `english`, `spanish_a`, `spanish_b`, `stt_latency_ms`, `latency_a_ms`, `latency_b_ms`, legacy `e2e_latency_ms` / `true_e2e_ms` / `silence_delay_ms`, `queue_wait_ms`, `stt_confidence`, `tps_a`, `qe_a`, `word_stability_pct`, `speaker` (with `--diarize`), session provenance, schema 2 sample metadata |
| `speaker_update` | Diarization label arrives after a final (`--diarize`) | `chunk_id`, `speaker`, `session_id` |
| `music_hold` | Energy/VAD heuristic hold state; can miss singing, not a music classification | `active: true\|false` |
| `rolling_stats` | Periodic session stats for the A/B display | `chunks`, `stt_avg_ms`, `a_avg_ms`, `true_e2e_avg_ms` |
| `text` | `--dry-run-text` and test markers | `text`, lang codes |
| `snapshot` | Reply to a display `resync` message | `session_id`, `seq`, `gap`, `reset`, `events` (see below) |

Every broadcast carries `session_id` and a producer-assigned `event_id` scoped to that session.
Preview IDs include a `:partial:` component and the first stream batch a `:stream:` component;
consumers treat event IDs as opaque identities rather than parsing them as chunk numbers.
Provenance fields (`session_kind` = `live`, `replay` or `synthetic`; `audio_source`;
`input_audio_path`; `input_audio_sha256`) are attached to finals so downstream review and
evaluation can separate live audio from file replay.

Capture `utterance_id` is distinct from final `chunk_id`. At authoritative final publication the
producer, delivery queue, health inventory and displays close the explicit session/utterance
identity against late partials. Ordinary previews can still arrive while the final computes.
Replacing that utterance's preview must preserve a newer utterance already on screen; never
substitute a final chunk counter for a missing utterance identity. Legacy events without the
identity keep their historical display fallback. Experimental closure at final admission is a
separate opt-in scheduling policy.

The "spanish_*" field names are historical: in `--lang es` sessions `english` carries the Spanish
source and `spanish_a` the English target; use `lang_config` labels for UI.

## Keepalive, resync and slow clients

**Keepalive.** The caption server sends a websocket ping every 20 s and closes a client that does
not answer within 60 s (`WS_PING_INTERVAL_S`, `WS_PING_TIMEOUT_S` in `dry_run_ab.py`). The long
timeout lets a busy inference step delay a pong without a false close. The TTS audio socket does
not use pings.

**`seq`.** Every broadcast carries an integer `seq`. It rises by one for each event in a session
and restarts when `session_id` changes. `event_id` stays an opaque string for telemetry; use `seq`
for ordering and for duplicate checks. Old displays ignore `seq`.

**Snapshot and resync.** The server keeps the last 64 finals and the live preview in
`tools/caption_log.py` (`CaptionLog`), also while no display is connected. A display sends
`{"type": "resync", "last_event_id": N}` after each open, where `N` is the last `seq` it showed
(`0` when none). The server answers with one `snapshot` to that client only:

- `events`: finals with `seq` greater than `N`, oldest first, then the current preview if it is
  newer than `N`. Each event is the original message.
- `gap`: `true` when finals older than the window were lost; the display may show a gap.
- `reset`: `true` when `N` is ahead of the server; treat all `events` as new.

A display unfolds `events` through its normal handler and drops any event with `seq` less than or
equal to the last one shown. A bad or missing `last_event_id` counts as `0`. A client that never
sends `resync` gets the same live captions as before and no snapshot.

After it sends `resync`, a display holds live events that carry a `seq` until the `snapshot`
arrives, then applies the snapshot and releases the held events in order. Without this, a live
event could raise the last `seq` first, and the snapshot would drop the missed finals. If no
snapshot comes within 3 s (an old server), the display releases the held events. The server needs
no change: the snapshot is built after the client joins, so it covers every earlier event.

**Slow clients.** `broadcast()` stays awaited: it sends to every client with `asyncio.gather`, in
the same order as before. Each send has a timeout (`SEND_TIMEOUT_S`, 2 s). A client that times
out or fails is counted as a send failure, removed from `ws_clients`, and closed with code 1013
in a background task. The display reconnects and sends `resync`, so it gets the finals it
missed from the snapshot. A healthy client is never delayed by more than the timeout. Queued
per-client delivery is the rejected `async_captions` arm
([`docs/latency_next_experiments.md`](../latency_next_experiments.md)); do not add it to the default path.

**Display behaviour.** On close, a display keeps its last caption, shows a small offline marker,
and reconnects after an exponential delay (1 s doubling to 15 s, with jitter). Pages for audience
phones and the projector request a Screen Wake Lock where the browser supports it, and ask again
when the tab becomes visible. The operator caption widget has its own retry client and does not
send `resync`.

## Timing semantics (schema 2)

Producer-side fields come from `tools/pipeline_timing.py` (`ChunkTiming.metrics()`):
`speech_end_to_final_ms` (last VAD-positive frame → final payload ready; `null` for non-real-time
replay), `vad_wait_ms`, `stt_queue_wait_ms`, `translation_queue_wait_ms`,
`finalization_overhead_ms`, `broadcast_ms`, `endpoint_reason`, `timing_source`. Legacy
`e2e_latency_ms` (submission → processing done) and `true_e2e_ms` (first speech observed →
processing done) remain for continuity and are **not** speech-end-to-display.

Display-side: `caption_telemetry.js` replies `caption_rendered` after two animation frames (a
render opportunity, not a measured photon) and only when its handler synchronously mutated the DOM
of a visible tab; a batch that changes nothing on screen produces no ACK. This applies to every
acknowledged message. `RenderTracker.acknowledge()` records `receive_to_render_ms`,
`send_to_ack_ms` and — only when the tab was visible — `speech_end_to_ack_upper_bound_ms`, which
includes the return network hop. Records land in `metrics/display_metrics_<session>.jsonl`.

The first `translation_stream` batch per chunk is acknowledged once per client with
`stage: "first_stream"`: this is the first-visible measure (speech end → first translated tokens
on screen, upper bound). It is reported separately from `complete` and is not a gate. A first
batch dropped by delivery coalescing, or ignored by a display, produces no ACK; later batches
cannot substitute for it. Hidden tabs and accelerated replay cannot satisfy caption-delivery
gates; see [`docs/evaluation/README.md`](../evaluation/README.md). The machine-timed replay
harness has no display client, so `first_visible_ms` only exists for sessions with a connected
browser.

## Operator SPA (port 9000)

`index.html` is organized for lay volunteers (start/stop captions, microphone and voice choice,
audience display / phone link with an inline QR, health list, caption preview, troubleshooting
`<details>`, support export); page behaviour and payload contracts are specified in
[`operator/README.md`](../../displays/operator/README.md). `app.js` drives `/api/session/{status,start,stop}`,
`/api/control/{pause,resume,vad,fallback,lang_flip}`, preflight (`/api/preflight`), capability
gating (`/api/capabilities`), device lists (`/api/devices`, `/api/audio/output-devices`), idle-only
device probes (`/api/audio/test-input`, `/api/audio/test-output` — native calls run in disposable
processes), metrics (`/api/metrics`), feature panels (`/api/features/verses`,
`/api/features/summary`, `/api/features/summary/{task_id}`, `…/cancel`) and `/healthz`.
`review.js` edits finalized chunks during or after a session through
`/api/review/{session}/segments` and exports approved corrections via
`/api/review/{session}/export` — original predictions and audio are never rewritten.
`/api/support/preview|export` builds scoped support bundles and `/api/storage/cleanup` removes
only regenerable completed-session logs (`operator_app/support.py`).

**Readiness:** `ready` comes only from the `tools/pipeline_health.py` channel surfaced by
`/api/session/status` (`loading → listening → ready` on the first input frame, `paused`,
`input_error`; `stale` after 3 s without a heartbeat), never from a process or a CSV header; the
pipeline itself fails a capture that delivers no samples within 5 s (`tools/isolated_audio.py`).
Polls that return an unchanged status do not churn the live region. Live-microphone acceptance
(#131) is still open: [device evidence](../evaluation/tts_routing_20260910/README.md),
`mac-live-mic-stall` / `issue-131-smoke` in [`docs/backlog.json`](../backlog.json).
Automation never opens the microphone or plays audio.

## Access

```bash
open http://localhost:8080/displays/audience_display.html   # operator machine
open http://localhost:9000/operator/                         # control plane
# Phones: scan the QR on the audience display, or http://<LAN-IP>:8080/displays/mobile_display.html
```

Audience phones need LAN access to ports 8080/8765 (8766 only for browser TTS audio); displays
reconnect on drops. The operator control plane on port 9000 binds to loopback by default and does
not need LAN exposure for audience captions.

## Adding a display

1. Include `display_connection.js` and `caption_telemetry.js`; wrap your socket handler with the telemetry helper so ACKs keep working, and make sure the handler mutates the DOM synchronously (otherwise no ACK is sent).
2. Handle `lang_config` first (labels + history reset), then `translation` partial/complete, `utterance_discarded`, `translation_start`, `translation_stream`, `speaker_update`, `music_hold`.
3. Treat `english` / `spanish_a` as source/target per `lang_config`, not by language.
4. Keep the page static (no build step); add it to `dry_run_ab.py`'s printed "Local displays" list if operators should see it.
5. Run HTML5 Tidy (the lint workflow runs it on `displays/*.html`; zero warnings expected) before committing.

## Display evaluation

`python -m evals.judge_display --session <id> --display audience --out <dir>`
replays logged partial and final captions. Use `--display phone` for the phone page.
The command captures screenshots at fixed intervals and asks hydrogen and neon-high
for rubric scores. Both judges need a passing calibration in
`evals/calibration/calibration.json`. The report includes streaming metrics and
individual judge reasons. Use `--metrics-dir <dir>` to select the session logs.

Use `--compare <config.json>` for a blinded comparison with both display orders.
The JSON object can specify `page` (`audience_display.html` or `mobile_display.html`)
and a `query` object for display URL parameters. The primary uses the selected page
and its default parameters. Both captures use the same reconstructed event stream.
The pairwise score is the primary display's mean outcome across the two orders.

The logs do not contain every websocket broadcast. Replay reconstructs partials and
finals from producer records. It cannot reconstruct token streams, discarded previews,
or connection interruptions from display ACK records. Screenshot timing and stream
metrics are estimates of the logged sequence, not display delivery measurements.
Accelerated replay cannot satisfy caption-delivery gates.

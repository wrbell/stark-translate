# D — Snappy and robust features

Board: [STATUS.md](STATUS.md). Web sources are leads (mostly issues and project
PRs).
Line references are at `main` @ `624ea3d`.

## Already built (do not re-propose)

- Isolated capture child with 5 s no-input and 3 s idle timeouts that raise
  `AudioCaptureError` and fail the session;
  bounded capture handoff (`tools/capture_handoff.py`).
- Health snapshots twice per second with a 3 s stale rule
  (`tools/pipeline_health.py`); work leases and session outcomes
  ([operator reliability](../../operator_reliability.md)); `--multiprocess`
  STT/translation workers (`workers.py`).
- Every caption carries an `event_id` (`SESSION_ID:sequence`) set in `broadcast`
  (`dry_run_ab.py` L4184).
- Displays reset history on a new `session_id`; the operator page backs off its
  metrics polling from 1 s to 15 s.
- Per-client send queues exist only in the opt-in `async_captions` path
  (`tools/caption_delivery.py`), which is a closed latency arm.

## Gaps found

| Gap | Where | Effect |
| --- | --- | --- |
| Caption and TTS websocket servers start with `ping_interval=None` | `dry_run_ab.py` L5754, L5764 | A half-open display connection is not detected by the server. |
| Displays reconnect on a fixed `RECONNECT_MS = 2000` with no backoff or jitter, and the server sends no snapshot of the current caption on connect | `displays/*_display.html` | After a reconnect the display waits for the next caption; behaviour on real TVs not tested. |
| The default awaited `broadcast` sends to all clients with `asyncio.gather` | `dry_run_ab.py` `broadcast` | One slow client can delay the call for every client (lead: websockets send waits on buffer drain, [docs](https://websockets.readthedocs.io/en/stable/reference/asyncio/server.html)). Size not measured. |
| A capture stall fails the session instead of recovering | capture child, `mac-live-mic-stall` | The operator must restart. A fresh child opens PortAudio again, so a respawn may recover a replugged device; this is not tested. |
| A Metal out-of-memory aborts the process instead of raising (lead: [mlx-lm #1015](https://github.com/ml-explore/mlx-lm/issues/1015)) | inference | Threads cannot survive it; only a supervised process can. |
| Diarization errors are broad `except Exception` per chunk | `features/live_diarize.py` | Silent degradation. |
| Music hold is an energy/VAD heuristic | hymn items #193/#194 | Singing can leak into captions. |

## Proposed work (cheap first)

| # | Item | Size (estimate) | Backlog |
| --- | --- | --- | --- |
| D1 | Websocket keepalive on (inference already runs in pools; check that pings are not starved), snapshot of the current caption on (re)connect, reconnect backoff with jitter, keep the last caption on screen, Wake Lock re-request | 1–2 days | `ws-keepalive-resync` |
| D2 | Isolate slow clients in the default path: a per-client send timeout or a bounded per-client queue (drop the oldest preview, never a final) | 0.5–1 day | `ws-keepalive-resync` |
| D3 | Event-loop lag probe and per-stage latency histograms in the session log | 0.5 day | `soak-2h-replay` |
| D4 | Recover from a capture stall: respawn the capture child (fresh PortAudio), reopen the selected or default device, tell the operator, keep the session | 1 day | `audio-hotplug-reinit` |
| D5 | 2 h `--audio-file` soak with RSS, Metal active memory and buffer count over time; fault injection (kill worker, drop displays, slow client) | 1 day + run time | `soak-2h-replay` |
| D6 | Stable-prefix preview display: committed words solid, unstable tail dim, never rewrite committed words before the final (mask-last-k or two-partial agreement) | 1–2 days + review | `display-stable-prefix` |
| D7 | Supervised inference process with heartbeat and warm restart (builds on `workers.py`) | 3–5 days | only if D5 shows leaks or aborts |

D6 changes what the audience sees, so it needs Willem's review and the
visible-browser timing method
(`visible-browser-timing-run`). D1–D5 do not change caption text.

## Not verified

- Wake Lock on the actual TV browsers.
- How long one slow client delays the awaited broadcast.
- Whether the current MLX models leak Metal buffers over 2 h.
- That a capture-child respawn recovers `mac-live-mic-stall`; that needs the
  attended microphone session.

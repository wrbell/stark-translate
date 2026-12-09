# D — Snappy and robust features

Board: [STATUS.md](STATUS.md). Web sources are leads (mostly issues and project
PRs).

## Already built (do not re-propose)

Isolated capture child with 5 s no-input and 3 s idle timeouts, bounded capture
handoff (`tools/capture_handoff.py`),
health snapshots twice per second with a 3 s stale rule
(`tools/pipeline_health.py`), work leases and session outcomes
([operator reliability](../../operator_reliability.md)), `--multiprocess`
STT/translation workers (`workers.py`),
display history reset on a new `session_id`, operator metrics backoff 1–15 s.

## Gaps found

| Gap | Where | Effect |
| --- | --- | --- |
| Caption and TTS websocket servers start with `ping_interval=None` | `dry_run_ab.py` L5754, L5764 | A half-open display connection is never found. |
| Displays reconnect every 2000 ms with no backoff or jitter, and get no state snapshot | `displays/display_connection.js` | After a reconnect the display gets no snapshot of the current caption; behaviour on real TVs not tested. |
| `broadcast()` has no backpressure (lead: [websockets docs](https://websockets.readthedocs.io/en/stable/reference/asyncio/server.html)) | caption server | One slow TV can fill its buffer. |
| PortAudio freezes the device list at `Pa_Initialize` (lead: [PortAudio HotPlug wiki](https://github.com/PortAudio/portaudio/wiki/HotPlug)) | capture child | A replugged or changed default device stays dead. Possible cause of the open P0 `mac-live-mic-stall`. |
| A Metal out-of-memory aborts the process instead of raising (lead: [mlx-lm #1015](https://github.com/ml-explore/mlx-lm/issues/1015)) | inference | Threads cannot survive it; only a supervised process can. |
| Diarization errors are broad `except Exception` per chunk | `features/live_diarize.py` | Silent degradation. |
| Music hold is an energy/VAD heuristic | hymn items #193/#194 | Singing can leak into captions. |

## Proposed work (cheap first)

| # | Item | Size (estimate) | Backlog |
| --- | --- | --- | --- |
| D1 | Websocket keepalive on (move inference off the loop if pings starve), `seq` numbers, snapshot on (re)connect, backoff with jitter, keep last caption on screen, Wake Lock re-request | 1–2 days | `ws-keepalive-resync` |
| D2 | Bounded per-client send queues with drop-oldest for captions | 0.5 day | `ws-keepalive-resync` |
| D3 | Event-loop lag probe and per-stage latency histograms in the session log | 0.5 day | `soak-2h-replay` |
| D4 | Capture watchdog on last-callback age; tear down, re-init PortAudio, reopen, tell the operator | 1 day | `audio-hotplug-reinit` |
| D5 | 2 h `--audio-file` soak with RSS, Metal active memory and buffer count over time; fault injection (kill worker, drop displays) | 1 day + run time | `soak-2h-replay` |
| D6 | Stable-prefix preview display: committed words solid, unstable tail dim, never rewrite committed words before the final (mask-last-k or two-partial agreement) | 1–2 days + review | `display-stable-prefix` |
| D7 | Supervised inference process with heartbeat and warm restart (builds on `workers.py`) | 3–5 days | only if D5 shows leaks or aborts |

D6 changes what the audience sees, so it needs Willem's review and the
visible-browser timing method
(`visible-browser-timing-run`). D1–D5 do not change captions.

## Not verified

- Wake Lock on the actual TV browsers.
- Whether the current MLX models leak Metal buffers over 2 h.
- That PortAudio re-init fixes `mac-live-mic-stall`; that needs the attended
  microphone session.

# B — Refactor for performance

Board: [STATUS.md](STATUS.md). This file comes from the repository survey; it
has no web sources.
Line references are at `main` @ `624ea3d`.

## Hotspots

| File | Lines | Problem |
| --- | --- | --- |
| `dry_run_ab.py` | 6,527 | One module with much module-level state: the asyncio loop, all thread pools (`_pipeline_pool` L230, `_pytorch_pool` L247, `_tts_pool` L269, `_io_pool` L2266), the VAD thread (L2383), model loaders (`load_whisper` L1144, `load_mlx_gemma` L1286, `load_cuda_translation_models` L1531), STT/translation wrappers that repeat `engines/` logic (`_run_stt_mlx` L3174, `_run_stt_faster_whisper` L3230, `translate_mlx*` L1865/L2004), the `MULTIPROCESS` branches and old A/B code. |
| `engines/cuda_engine.py` | 1,161 | faster-whisper, HF Gemma, HF streaming Gemma and `MarianCT2Engine` together. Marian also runs on the Mac. |
| `engines/mlx_engine.py` | 1,061 | Whisper and Gemma engines plus free functions. |
| `engines/factory.py` | — | llama.cpp is not in the factory; `dry_run_ab.py` builds `engines/llamacpp_engine.py` itself (L1500–1581, L5583). |
| `tools/` | several 1,400–1,700-line scripts | Overlapping benchmark scripts in `tools/` and `scripts/benchmarks/`. |

## Target shape

```mermaid
flowchart LR
  cli["operator_app / CLI"] --> session["pipeline.session"]
  session --> audio["pipeline.audio<br/>capture child + handoff"]
  session --> vad["pipeline.vad"]
  vad --> sched["pipeline.scheduler<br/>partials, finals, deadlines"]
  sched --> stt["pipeline.stt"]
  sched --> mt["pipeline.translate"]
  stt --> fac["engines.factory"]
  mt --> fac
  sched --> out["pipeline.broadcast<br/>websocket, TTS, persistence"]
```

- One `Session` object owns the state that module globals hold now.
- `engines/factory.py` is the only place that picks an engine (move the
  llama.cpp choice in; move Marian to its own module).
- `dry_run_ab.py` stays as a thin entry point until every caller moves.

## Rules for the work

- Each step is an output-identical engineering change near 100 lines and merges
  on the paired identity screen
  (byte-identical finals; p95 within max(5 %, 100 ms); previews within 2 pp;
  Metal within 1 GiB — the
  [series 4](../series4_20260912/STATUS.md) policy).
- Do the library bump ([C](C-libraries.md)) first, so a refactor diff and a
  library diff never share a screen.
- Remove leftover A/B code only where #232 (TranslateGemma defaults removed)
  already made it unreachable, and show that in replay.
- Keep `workers.py` (`--multiprocess`) working; it is the base for a supervised
  inference process in [D](D-robustness.md).

## Suggested first slices

1. Move module-level session state into a `SessionState` dataclass with no
   behaviour change.
2. Extract the loaders into `pipeline/loaders.py`.
3. Move llama.cpp selection into `engines/factory.py`; move `MarianCT2Engine`
   into its own module.
4. Extract the scheduler (partials, finals, deadlines) with replay tests.
5. Extract broadcast (websocket, TTS, persistence).

Backlog: `pipeline-module-split`.

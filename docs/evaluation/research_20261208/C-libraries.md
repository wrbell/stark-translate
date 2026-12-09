# C — Library upgrades

Board: [STATUS.md](STATUS.md). Versions come from PyPI JSON and GitHub release
pages read on 2026-12-08.
Rows marked "checked" were confirmed on a primary page; the rest are leads.

## Current pins (repository)

The Mac runtime lock `constraints/macos-arm64-py311-runtime.txt` has 122 exact
pins, among them mlx 0.32.2, mlx-lm 0.31.3,
mlx-whisper 0.4.3, parakeet-mlx 0.5.2, mlx-optiq 0.4.34, torch 2.13.0,
torchaudio 2.11.0, silero-vad 6.2.1,
ctranslate2 4.7.1, transformers 5.12.1, numpy 2.3.5, fastapi 0.141.1, websockets
16.0.
There is no lock for the CUDA or CPU extras. Dependabot for pip is off;
pip-audit is the security gate.

## Latest versions (2026-12-08)

| Package | Pinned | Latest | Notes |
| --- | --- | --- | --- |
| mlx | 0.32.2 | 0.32.5 (checked) | Deadlock and stream fixes; sliding-window and small-M quantized kernels; `unstack`/`broadcast_arrays` return tuples. |
| mlx-lm | 0.31.3 | 0.32.2 (checked) | Needs `transformers>=5.7`. No MTP support in the notes. |
| parakeet-mlx | 0.5.2 | 0.8.0 (checked) | Default model `parakeet-tdt-0.6b-v3`; `transcribe_stream`. No changelog. |
| mlx-whisper | 0.4.3 | 0.4.3, 2025-08-29 (checked) | No release in 15 months. Maintenance risk for the ES path. |
| torch | 2.13.0 | 2.15.0 | 2.14 removes `torch.cholesky`/`qr`; 2.15 blocks `import torch` reload and writes checkpoints that 2.14 cannot read; CUDA 13.2 default. |
| torchaudio | 2.11.0 | 2.11.1 | Maintenance mode. `load`/`save` call TorchCodec. |
| torchcodec | — | 1.0.0 | `WavDecoder` reads WAV without FFmpeg. Fixes the known TorchCodec break for WAV input. |
| transformers | 5.12.1 | 5.27.0 | Releases every few days. 5.25 sets `use_kernels=True` by default; 5.24 renames cache arguments. |
| ctranslate2 | 4.7.1 | 4.9.2 (checked) | Experimental Apple MPS backend (`device="mps"`). |
| silero-vad | 6.2.1 | 6.3 | The `audio`/`all` extras pin `torchaudio<2.10`; install the core package only. |
| numpy | 2.3.5 | 2.5.5 (checked: needs Python ≥ 3.12) | 2.4.x is the last line for Python 3.11. |
| fastapi / uvicorn / websockets | 0.141 / 0.52 / 16.0 | 0.166 / 0.56 / 17.4 | fastapi now uses Starlette 1.x. |
| pyannote.audio | — | 4.2.0 | API renames in 4.0–4.1. |
| unbabel-comet | — | 2.2.7 | Pins `transformers<5` and `numpy<2`. Keep it in a separate evaluation environment. |
| uv | — | 0.13.13 | `uv.lock` plus `uv export --format pylock.toml` (PEP 751). |

Python: 3.11 reaches end of life in 2027-10, 3.12 in 2028-10
([devguide](https://devguide.python.org/versions/)).
Free-threaded Python does not help: the MLX single-queue rule stays, and several
dependencies have no free-threaded support.

## Upgrade order

```mermaid
flowchart LR
  b[Freeze replay baseline\non current venv] --> p[Python 3.12 + uv.lock\nnumpy 2.4 → 2.5]
  p --> m[MLX group\nmlx, mlx-lm, parakeet-mlx, transformers pin]
  m --> a[Audio group\ntorch, torchaudio, torchcodec]
  a --> s[Serving group\nfastapi, starlette, uvicorn, websockets]
  s --> h[Hold list review]
```

- Every group merges on a paired identity screen against the frozen baseline.
  `stt_env` stays untouched as the rollback.
- Make a new environment for each step (for example `venv312`), point
  `.stark-python` at it only after the screen passes.
- Add a CUDA/Windows lock (`uv.lock` resolves per platform) so the Docker image
  and the MSI install the same versions.
- Hold: unbabel-comet (separate env), mlx-whisper (find a maintained ES path,
  see [A](A-acceleration.md) A3), CT2 MPS (experimental), silero-vad extras.

## Risks to test

- Audio loading through TorchCodec on Mac and Windows (WAV, float WAV,
  resampling to 16 kHz).
- Marian and Whisper in transformers 5.2x (cache argument names, `use_kernels`
  download behaviour).
- Pinned model revisions in `models.lock.json` against new tokenizer file
  handling.
- numpy 2.5 seeded `Generator` changes in test fixtures.
- numba/libomp on macOS after any torch bump.
- CUDA 12 (CT2) and CUDA 13 (torch) runtimes side by side on Windows.

Backlog: `deps-py312-uv-lock`, `deps-mlx-group`, `deps-torch-audio-group`.

## Not verified

- Upload dates for most packages; actual cp312/cp314 wheel lists for
  ctranslate2, numba and parakeet-mlx.
- torchcodec 1.0's minimum torch version.
- Whether mlx-whisper has a maintained fork.

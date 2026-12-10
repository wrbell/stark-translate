# A — Runtime acceleration (Mac and NVIDIA)

Board: [STATUS.md](STATUS.md). Web findings are leads; check each before a
screen declares it.

## Where the time goes now (repository evidence)

- Silence-final median ≈ 0.5 s silence trigger + Parakeet ≈ 0.4 s + Gemma E4B ≈
  0.75–1.0 s for Gemma-routed finals
  ([registry](../../latency_next_experiments.md),
  [L1](../overnight_20260911/L1-silence-stages/README.md)).
- Worst-decile tails are translation-dominated, and about 86 partial STT calls
  per 360 s run overlap a Gemma call.
- Every hypothesis that keeps the model, the token count and the goal metric is
  closed. The registry names three open levers:
  a smaller or faster final model (with quality review), fewer output tokens, or
  a goal on the first-token measure.

The new candidates below either reduce GPU contention (STT off the GPU), change
the STT model (one trained for streaming),
or change the final model. None of them re-runs a closed arm.

## Mac candidates

| # | Candidate | Mechanism | Lead evidence | Risk | Backlog |
| --- | --- | --- | --- | --- | --- |
| A1 | MLX 0.32.5, mlx-lm 0.32.2, parakeet-mlx 0.8.0, with mlx-optiq at a compatible version (TBD) | Engineering bump: deadlock fixes (0.32.3–0.32.4), sliding-window attention and small-M quantized kernels (0.32.5) | [mlx releases](https://github.com/ml-explore/mlx/releases), [mlx-lm releases](https://github.com/ml-explore/mlx-lm/releases), [parakeet-mlx PyPI](https://pypi.org/project/parakeet-mlx/) | Low if finals stay byte-identical; mlx-optiq compatibility unknown. Paired identity screen. | `deps-mlx-group` |
| A2 | English STT on the Neural Engine | Core ML Parakeet in a Swift helper (FluidAudio) frees the GPU for Gemma, so partial STT stops competing with translation | FluidAudio README: Parakeet TDT v3 on the ANE; one third-party clip test on an M4 gives ≈ 0.19 s vs ≈ 0.50 s for parakeet-mlx ([FluidAudio](https://github.com/FluidInference/FluidAudio), lead) | Medium–high. New Swift process and IPC; ANE and GPU share memory bandwidth (contention not measured). | `mac-ane-stt-offload` |
| A3 | NVIDIA Nemotron cache-aware streaming STT | A model trained for chunked streaming (80–1120 ms chunks, fixed right context) with punctuation. The closed `streaming_stt` arm instead ran the offline Parakeet TDT model through parakeet-mlx's `transcribe_stream` | [Nemotron EN card](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b) (checked); [Nemotron 3.5 multilingual card](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) (EN+ES, language ID, lead) | Medium. MLX ports are community conversions. WER on sermon audio is unknown. The screen must state why the mechanism differs from the closed arm. | `nemotron-streaming-stt-screen` |
| A4 | Final model size or quant | Fewer bytes per token: official E4B QAT, NVFP4 (faster FP4 Metal path in 0.32.x), or E2B for short finals | Gemma 4 QAT and NVFP4 notes (lead). No E4B NVFP4 benchmark on M3 Pro found. | Medium. Changes output, so it needs a quality review ([P4 packet](../series4_20260912/P4-marian-band-packet/README.md) method). | `final-model-quant-screen` |
| A5 | `mx.compile` the STT encoder | Shorter GPU kernels wait less behind decode | One anecdotal report (lead) | Medium. Output-identical, so an identity screen. | fold into a `deps-mlx-group` follow-up |
| A6 | Apple SpeechAnalyzer / Translation framework | OS models on the ANE | Third-party English tests only (lead). Swift only. | High. No Spanish data. | not proposed now |

Closed and not proposed: Gemma 4 MTP on MLX, E2B draft, serial finals, Spanish
Parakeet v3, the incremental STT arms.
A lead from mlx-vlm also shows weak MTP gain on E4B (1.56× at batch 4, about
1.0× at batch 16,
[README](https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/speculative/drafters/gemma4_assistant/README.md)),
which agrees with the closed row.

## NVIDIA candidates (A2000 = benchmark machine, RTX 2070 = production)

Repository state: WSL A2000 measured E4B Q4_K_M via llama-server p50 473 ms; W16
Whisper CT2 353 ms; Marian 57 ms
([CUDA proposal](../../cuda_latency_proposal.md)). Its scripts are still
unexecuted. `lite-cuda-8gb` (Whisper turbo CT2,
Marian, Gemma 4 E2B on a CUDA llama-server) is implemented but has not run on
native Windows or the RTX 2070
(`rtx2070-native-validation`). The new item `windows-native-cuda-stack` adds
what that item does not cover: latency numbers
on the 2070 and whether E4B finals fit the 8 GB budget.

| Component | Native Windows choice | Notes (leads unless marked) |
| --- | --- | --- |
| Final MT | llama.cpp CUDA build (already pinned b10883) with Gemma 4 E4B or E2B GGUF | llama.cpp added Gemma 4 MTP drafting in PR #24282 (2026-06-08, lead). One RTX 3050 test: 58 → 100 tok/s with 2 drafted tokens (lead). A crash report with flash attention on. On CUDA the MTP bench is already in the proposal (`scripts/cuda/bench_mtp.sh`). |
| ES STT | faster-whisper 1.2.1 + CTranslate2 4.9.x, large-v3-turbo, `int8_float16` | CT2 Windows wheels: CUDA 12 runtime (install `nvidia-cublas-cu12`); CUDA 13 target of 4.9.2 is TBD (see STATUS). faster-whisper has had no release since 2025-10-31 (lead). |
| EN STT | Whisper CT2 (current), or Parakeet via ONNX Runtime (`onnx-asr`, sherpa-onnx) | Parakeet TDT ONNX is offline (chunked). NeMo cache-aware streaming is Linux/WSL only (lead). |
| Previews | Marian CT2 on CPU or CUDA 12 | Unchanged. |
| Not viable natively | TensorRT-LLM (Windows deprecated), vLLM (WSL only), NeMo (Linux only) | leads |

RTX 2070 limits: 8 GB VRAM and sm_75 (Turing). PyTorch ≥ 2.11 CUDA 13 wheels
still support Turing (they dropped Maxwell/Pascal, lead).
The Docker image builds llama.cpp for sm_89 only (`Dockerfile` `CUDA_ARCHS=89`),
so it does not serve the 2070.
WSL microphone capture goes through WSLg PulseAudio and is a poor fit for live
capture (lead).

## Proposed order

1. Run the open `cuda-latency-proposal` scripts on the A2000 (hardware is back).
2. RTX 2070 native Lite smoke (`rtx2070-native-validation`), then
   `windows-native-cuda-stack`.
3. Mac: A1 (identity screen) after the Python/lock move in [C](C-libraries.md);
   then A2 and A3 as declared screens; A4 with a quality review.

## Not verified

- Any measured latency for Nemotron streaming, Core ML Parakeet or E4B NVFP4 on
  an M3 Pro.
- ANE vs GPU contention on an M3 Pro.
- Whether the llama.cpp MTP flash-attention crash is fixed.
- CTranslate2 4.9.2 Windows wheel CUDA target.
- Spanish WER of Nemotron 3.5 streaming on sermon audio; the card gives FLEURS
  only.
- Which mlx-optiq version works with mlx 0.32.5.

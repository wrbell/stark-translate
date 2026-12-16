# Eval v2 metric self-test (2026-12-16)

State: MetricX-24 (Large and XL, reference and QE), COMET-22, chrF++ and
BLEU work on the RTX 2000 Ada. XCOMET-XL and CometKiwi-XL are not
available: their Hugging Face repositories are gated (HTTP 401), and the
box has no token.

## Method

- Venv `/mnt/e/venvs/stark-eval` (Python 3.12, torch 2.15.0,
  transformers 4.57.6, unbabel-comet 2.2.7), built by
  `evals/gpu/download_and_selftest.sh`.
- 20 segments: 10 × "In the beginning was the Word." and
  10 × "Grace and peace to you.". The correct Spanish (equal to the
  reference) is scored against a wrong Spanish with the opposite meaning.
  Each scorer must rank the correct output higher. MetricX is
  lower-is-better (0 to 25).
- Time includes the model load. VRAM is `torch.cuda.max_memory_allocated`.
  (For a serving budget, use the nvidia-smi sampler instead.)

## Results

| Scorer | Correct | Wrong | Time (s) | VRAM peak (GiB) |
| --- | ---: | ---: | ---: | ---: |
| chrF++ | 100.000 | 12.341 | 17.7 | 0 |
| BLEU | 100.000 | 8.262 | 0.0 | 0 |
| COMET-22 | 0.983 | 0.484 | 102.8 | 2.20 |
| MetricX-24 Large, reference | 0.204 | 16.138 | 61.9 | 4.80 |
| MetricX-24 Large, QE | 1.382 | 7.102 | 20.4 | 4.78 |
| MetricX-24 XL bf16, reference | 0.354 | 10.700 | 54.5 | 7.05 |
| MetricX-24 XL bf16, QE | 0.947 | 9.297 | 54.5 | 7.02 |
| XCOMET-XL | not run | not run | gated | gated |
| CometKiwi-23-XL | not run | not run | gated | gated |

Every available scorer ranks the correct output first. The MetricX
read-out in `evals/metrics_mt.py` was written without a reference run
(PR #239). It gives values in the expected range and in the expected
direction.

## Environment faults found and fixed

- `unbabel-comet` 2.2.7 pins `protobuf<5`. `sentencepiece` 0.2.3 has
  generated code that needs protobuf ≥ 5 (`runtime_version`), so the
  MetricX tokenizer failed to import. Fix: pin `sentencepiece==0.2.0`.
- COMET imports `pkg_resources`, which setuptools 81 removed. Fix: pin
  `setuptools<81`.

## Open

- XCOMET-XL and CometKiwi-XL need a Hugging Face token with the licence
  accepted on both repository pages. Until then, the Eval v2 gate uses
  MetricX-24, COMET-22, chrF++, the term suite and the judges.

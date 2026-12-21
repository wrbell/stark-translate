"""NVIDIA NeMo models: Parakeet TDT 0.6B v3 and Canary 1B v2 (venv `stark-nemo`).

Both load from the pinned `.nemo` file in the HF snapshot. Parakeet v3 picks the
language by itself and gives no language result. Canary takes `source_lang` and
`target_lang`; for ASR both are the spoken language.
"""

from __future__ import annotations

import logging
from pathlib import Path

from .base import SttCandidate, resolve_snapshot


def nemo_texts(result) -> list[str]:
    """NeMo versions differ: a list of strings, a list of Hypothesis, or a tuple of those."""
    if isinstance(result, tuple):
        result = result[0]
    return [r if isinstance(r, str) else getattr(r, "text", str(r)) for r in result]


log = logging.getLogger(__name__)


def _to_device(obj, device):
    """Move tensors in a (nested) tuple, list or dict to `device`."""
    if isinstance(obj, tuple):
        return tuple(_to_device(o, device) for o in obj)
    if isinstance(obj, list):
        return [_to_device(o, device) for o in obj]
    if isinstance(obj, dict):
        return {k: _to_device(v, device) for k, v in obj.items()}
    return obj.to(device) if hasattr(obj, "to") else obj


def run_preprocessor_on_cpu(preprocessor, device) -> None:
    """Run the NeMo audio preprocessor (STFT and mel filterbank) on the CPU, then return its features to `device`.

    On WSL2 with driver 596.71 the first `torch.stft` on CUDA inside the NeMo preprocessor raised
    `RuntimeError: CUDA driver error: unknown error`. The features are cheap to compute on the CPU
    (fp32, same code), and the encoder and decoder stay on the GPU. The output equals the GPU
    features up to float rounding.
    """
    preprocessor.to("cpu")
    preprocessor.register_forward_pre_hook(
        lambda mod, args, kwargs: (_to_device(args, "cpu"), _to_device(kwargs, "cpu")), with_kwargs=True
    )
    preprocessor.register_forward_hook(lambda mod, args, out: _to_device(out, device))


def disable_expandable_segments(dl_module=None, torch_module=None) -> None:
    """Keep PyTorch expandable segments off for NeMo `transcribe` on CUDA.

    NeMo's lhotse dataloader turns them on for every `transcribe` call. On WSL2 that gave
    `RuntimeError: CUDA driver error: unknown error` in the encoder, also with cuDNN off; with them
    off the same clip transcribed (repro 2026-12-18, /mnt/e/data/stt_screen/nemo_repro_20261218).
    """
    if dl_module is None:
        from nemo.collections.common.data.lhotse import dataloader as dl_module
    if torch_module is None:
        import torch as torch_module
    dl_module.maybe_set_cuda_expandable_segments = lambda enabled: None
    torch_module.cuda.memory._set_allocator_settings("expandable_segments:False")


class _NemoBase(SttCandidate):
    def __init__(self) -> None:
        super().__init__()
        self.model = None

    def _load(self) -> None:
        import nemo.collections.asr as nemo_asr

        root = Path(resolve_snapshot(self.lock_entry, self.opts.get("local_only", True)))
        files = sorted(root.glob("*.nemo"))
        if not files:
            raise FileNotFoundError(f"{self.name}: no .nemo file in {root}")
        # option `cpu_restore` (default true): read the weights on the CPU, then move them to the GPU, as a
        # live engine does. false: restore straight onto the device (a larger load-time VRAM peak).
        on_cuda = self.device.startswith("cuda")
        cpu_restore = bool(self.opts.get("cpu_restore", True)) and on_cuda
        map_location = "cpu" if cpu_restore else self.device
        self.model = nemo_asr.models.ASRModel.restore_from(str(files[0]), map_location=map_location)
        self.model.eval()
        if on_cuda:
            self.model.to(self.device)
        self._after_restore()

    def _after_restore(self) -> None:
        """Option `cpu_preprocessor` (default True): features on the CPU. Set it to false for GPU features."""
        on = bool(self.opts.get("cpu_preprocessor", True))
        log.warning("%s: cpu_preprocessor=%s (NeMo STFT and mel features %s)", self.name, on,
                    "run on the CPU, features move to " + self.device if on else "run on " + self.device)  # fmt: skip
        if on:
            run_preprocessor_on_cpu(self.model.preprocessor, self.device)
        if self.device.startswith("cuda") and not self.opts.get("expandable_segments", False):
            disable_expandable_segments()  # option `expandable_segments` (default false)
        if self.device.startswith("cuda") and not self.opts.get("cuda_graphs", False):
            # option `cuda_graphs` (default false): parakeet-v3 hit "an illegal memory access" in the
            # CUDA-graph TDT greedy decoder on WSL2 (GPU queue jobs 72 and 74, 2026-12-18)
            getattr(self.model, "disable_cuda_graphs", lambda: None)()
        self._chunk_subsampling()

    def _chunk_subsampling(self) -> None:
        """Option `subsampling_chunking` (default 1): factor for the FastConformer subsampling convolutions.

        NeMo documents that the depthwise-striding subsampling can exceed cuDNN and int32 limits on long or
        batched audio. `change_subsampling_conv_chunking_factor(1)` splits the convolution only when needed
        (auto). A power of 2 (2, 4, ...) always splits the batch into that many chunks. 0 or false: do not
        call it (the model config decides). Never use -1 here: in NeMo 2.x it disables chunking and then
        calls `conv(x)` without `lengths`, which raises a TypeError.
        The output text is the same; only the memory use of that layer changes.
        """
        raw = self.opts.get("subsampling_chunking", 1)
        factor = 0 if raw is False else 1 if raw is True else int(raw)
        fn = getattr(self.model, "change_subsampling_conv_chunking_factor", None)
        log.warning("%s: subsampling_chunking=%s%s", self.name, factor, "" if fn else " (model has no such method)")
        if factor and fn is not None:
            fn(factor)

    def _batch_size(self, paths) -> int:
        """Option `nemo_batch_size`: the batch size NeMo uses inside one `transcribe` call (default: all clips)."""
        nb = self.opts.get("nemo_batch_size")
        return max(1, min(int(nb), len(paths))) if nb else len(paths)

    def describe(self) -> dict:
        d = super().describe()
        d["cpu_restore"] = bool(self.opts.get("cpu_restore", True))
        d["cpu_preprocessor"] = bool(self.opts.get("cpu_preprocessor", True))
        d["subsampling_chunking"] = self.opts.get("subsampling_chunking", 1)
        d["nemo_batch_size"] = self.opts.get("nemo_batch_size")
        d["expandable_segments"] = bool(self.opts.get("expandable_segments", False))
        d["cuda_graphs"] = bool(self.opts.get("cuda_graphs", False))
        return d


class Parakeet(_NemoBase):
    name = "parakeet-v3"
    lock_entry = "parakeet-tdt-0.6b-v3"

    def _transcribe(self, paths, lang):
        res = self.model.transcribe(list(paths), batch_size=self._batch_size(paths), verbose=False)
        return nemo_texts(res), [None] * len(paths)


class Canary(_NemoBase):
    name = "canary-v2"
    lock_entry = "canary-1b-v2"

    target_lang: str | None = None  # None: ASR, the target is the spoken language

    def _transcribe(self, paths, lang):
        res = self.model.transcribe(
            list(paths),
            source_lang=lang,
            target_lang=self.target_lang or lang,
            batch_size=self._batch_size(paths),
            verbose=False,
        )
        return nemo_texts(res), [None] * len(paths)


class CanaryAst(Canary):
    """Canary direct speech translation: English speech in, Spanish text out (a measurement, never a default)."""

    name = "canary-v2-ast-es"
    target_lang = "es"

    def describe(self) -> dict:
        return {**super().describe(), "target_lang": self.target_lang}

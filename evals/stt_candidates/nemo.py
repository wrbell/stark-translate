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
        self.model = nemo_asr.models.ASRModel.restore_from(str(files[0]), map_location=self.device)
        self.model.eval()
        if self.device.startswith("cuda"):
            self.model.to(self.device)
        self._after_restore()

    def _after_restore(self) -> None:
        """Option `cpu_preprocessor` (default True): features on the CPU. Set it to false for GPU features."""
        on = bool(self.opts.get("cpu_preprocessor", True))
        log.warning("%s: cpu_preprocessor=%s (NeMo STFT and mel features %s)", self.name, on,
                    "run on the CPU, features move to " + self.device if on else "run on " + self.device)  # fmt: skip
        if on:
            run_preprocessor_on_cpu(self.model.preprocessor, self.device)

    def describe(self) -> dict:
        d = super().describe()
        d["cpu_preprocessor"] = bool(self.opts.get("cpu_preprocessor", True))
        return d


class Parakeet(_NemoBase):
    name = "parakeet-v3"
    lock_entry = "parakeet-tdt-0.6b-v3"

    def _transcribe(self, paths, lang):
        res = self.model.transcribe(list(paths), batch_size=len(paths), verbose=False)
        return nemo_texts(res), [None] * len(paths)


class Canary(_NemoBase):
    name = "canary-v2"
    lock_entry = "canary-1b-v2"

    def _transcribe(self, paths, lang):
        res = self.model.transcribe(
            list(paths), source_lang=lang, target_lang=lang, batch_size=len(paths), verbose=False
        )
        return nemo_texts(res), [None] * len(paths)

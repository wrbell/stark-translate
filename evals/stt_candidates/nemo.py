"""NVIDIA NeMo models: Parakeet TDT 0.6B v3 and Canary 1B v2 (venv `stark-nemo`).

Both load from the pinned `.nemo` file in the HF snapshot. Parakeet v3 picks the
language by itself and gives no language result. Canary takes `source_lang` and
`target_lang`; for ASR both are the spoken language.
"""

from __future__ import annotations

from pathlib import Path

from .base import SttCandidate, resolve_snapshot


def nemo_texts(result) -> list[str]:
    """NeMo versions differ: a list of strings, a list of Hypothesis, or a tuple of those."""
    if isinstance(result, tuple):
        result = result[0]
    return [r if isinstance(r, str) else getattr(r, "text", str(r)) for r in result]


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

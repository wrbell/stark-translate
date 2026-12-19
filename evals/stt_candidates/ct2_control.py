"""Control arm: the W16 CTranslate2 Whisper turbo, the CUDA STT default (venv `stark-cuda312`).

It calls faster-whisper the way `engines/cuda_engine.py` does (`condition_on_previous_text=False`,
default beam, no quality fallback), so the control is the live path without the engine wrapper.
The model path is `$STARK_W16_CT2`, or `adapters/whisper_turbo_ct2/active` in the main checkout.
"""

from __future__ import annotations

import os
from pathlib import Path

from .base import SttCandidate, load_audio_16k

DEFAULT_PATHS = (
    "/mnt/e/code/stark-translate/adapters/whisper_turbo_ct2/active",
    "/mnt/e/code/stark-translate/whisper_ct2/W16_mixed_w7",
)


BEAM = 5  # the faster-whisper default, written out so the report can record it


def find_w16() -> str:
    env = os.environ.get("STARK_W16_CT2")
    for cand in ([env] if env else []) + list(DEFAULT_PATHS):
        if Path(cand, "model.bin").exists():
            return str(Path(cand).resolve())
    raise FileNotFoundError("W16 CT2 model not found; set STARK_W16_CT2 to the directory with model.bin")


class W16Control(SttCandidate):
    name = "w16-ct2"
    lock_entry = ""
    flash_attention = False

    def __init__(self) -> None:
        super().__init__()
        self.model = None
        self.path = ""

    def _load(self) -> None:
        from faster_whisper import WhisperModel

        self.path = self.opts.get("model_path") or find_w16()
        self.model = WhisperModel(
            self.path,
            device=self.device,
            compute_type=self.opts.get("compute_type", "int8_float16"),
            local_files_only=True,
            flash_attention=self.flash_attention,
        )

    def describe(self) -> dict:
        d = super().describe()
        d["model_path"] = self.path
        d["flash_attention"] = self.flash_attention
        return d

    def decoding(self) -> dict:
        return {"beam": BEAM, "condition_on_previous_text": False, "clips_per_call": 1}

    def _transcribe(self, paths, lang):
        texts = []
        for p in paths:
            segs, _ = self.model.transcribe(
                load_audio_16k(p), language=lang, beam_size=BEAM, condition_on_previous_text=False
            )
            texts.append(" ".join(s.text.strip() for s in segs).strip())
        return texts, [None] * len(paths)


class W16ControlFA(W16Control):
    """The same W16 model and decoding, with CTranslate2 flash attention (sm_80+, fp16 activations).

    Plan Phase 2 item "W16 CT2 4.9.3 with encoder flash attention": only the attention kernel changes.
    """

    name = "w16-ct2-fa"
    flash_attention = True

"""Control arm: the W16 CTranslate2 Whisper turbo, the CUDA STT default (venv `stark-cuda312`).

`w16-ct2` calls faster-whisper the way `engines/cuda_engine.py` does when no beam is given
(`condition_on_previous_text=False`, faster-whisper's default beam 5, no prompt, no quality fallback).
The live CUDA pipeline (`dry_run_ab.py`) decodes greedily with a sermon prompt: that is `w16-ct2-live`.
The model path is `$STARK_W16_CT2`, or `adapters/whisper_turbo_ct2/active` in the main checkout.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path

from .base import SttCandidate, load_audio_16k

DEFAULT_PATHS = (
    "/mnt/e/code/stark-translate/adapters/whisper_turbo_ct2/active",
    "/mnt/e/code/stark-translate/whisper_ct2/W16_mixed_w7",
)


BEAM = 5  # the faster-whisper default, written out so the report can record it
LIVE_PIPELINE = Path(__file__).resolve().parents[2] / "dry_run_ab.py"


def live_prompts(path: Path = LIVE_PIPELINE) -> dict[str, str]:
    """The live pipeline's static Whisper prompts (WHISPER_PROMPT_EN/_ES), read from its source.

    Parsed with ast so the screen never imports the pipeline module and never keeps a stale copy.
    """
    out = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ("WHISPER_PROMPT_EN", "WHISPER_PROMPT_ES"):
                out[name[-2:].lower()] = ast.literal_eval(node.value)
    if set(out) != {"en", "es"}:
        raise ValueError(f"{path}: WHISPER_PROMPT_EN/_ES not found as literal assignments")
    return out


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


class W16LiveControl(W16Control):
    """W16 decoded as the live CUDA pipeline does: greedy (`--beam-size` default 1) with the static sermon
    prompt of `dry_run_ab.py` as `initial_prompt`. The live path also appends the last 100 characters of the
    previous transcription to the prompt and can retry low-confidence clips with a fallback model; a screen
    of independent clips has neither.
    """

    name = "w16-ct2-live"
    beam = 1

    def _load(self) -> None:
        super()._load()
        self.prompts = live_prompts()

    def decoding(self) -> dict:
        return {
            "beam": self.beam,
            "condition_on_previous_text": False,
            "clips_per_call": 1,
            "initial_prompt": "dry_run_ab WHISPER_PROMPT_<lang>",
        }

    def _transcribe(self, paths, lang):
        texts = []
        for p in paths:
            segs, _ = self.model.transcribe(
                load_audio_16k(p),
                language=lang,
                beam_size=self.beam,
                condition_on_previous_text=False,
                initial_prompt=self.prompts[lang],
            )
            texts.append(" ".join(s.text.strip() for s in segs).strip())
        return texts, [None] * len(paths)

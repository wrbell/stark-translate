"""Control arm: the W16 CTranslate2 Whisper turbo, the CUDA STT default (venv `stark-cuda312`).

`w16-ct2` calls faster-whisper the way `engines/cuda_engine.py` does when no beam is given
(`condition_on_previous_text=False`, faster-whisper's default beam 5, no prompt, no quality fallback).
The live CUDA pipeline (`dry_run_ab.py`) decodes greedily with a sermon prompt: that is `w16-ct2-live`.
The model path is `$STARK_W16_CT2`, or `adapters/whisper_turbo_ct2/active` in the main checkout.
`w17-ct2-live` is the same live decode on the W17 CT2 model (`$STARK_W17_CT2`): only the adapter differs.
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


W17_DEFAULT_PATH = "/mnt/e/data/stt_screen/models/w17_ct2"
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


def live_confidence(avg_logprobs) -> float | None:
    """The live pipeline's `stt_confidence`: mean segment avg_logprob, 1 + mean clamped to [0, 1], 2 decimals.

    Mirrors `dry_run_ab._run_stt_faster_whisper` and `engines/cuda_engine.py`. Segments without an
    avg_logprob (None) are skipped; no value at all gives None.
    """
    vals = [v for v in avg_logprobs if v is not None]
    if not vals:
        return None
    return round(min(1.0, max(0.0, 1.0 + sum(vals) / len(vals))), 2)


def segment_stats(segs) -> dict:
    """Per-clip confidence fields from faster-whisper segments (attributes read as the live pipeline does)."""
    meta = [{k: getattr(s, k, None) for k in ("avg_logprob", "no_speech_prob", "compression_ratio")} for s in segs]
    lp = [m["avg_logprob"] for m in meta if m["avg_logprob"] is not None]
    nsp = [m["no_speech_prob"] for m in meta if m["no_speech_prob"] is not None]
    cr = [m["compression_ratio"] for m in meta if m["compression_ratio"] is not None]
    return {
        "n_segments": len(meta),
        "avg_logprob_segments": lp,
        "avg_logprob": sum(lp) / len(lp) if lp else None,
        "stt_confidence": live_confidence(lp),
        "no_speech_probs": nsp,
        "no_speech_prob": max(nsp) if nsp else None,  # the live filter takes the max over segments
        "compression_ratios": cr,
        "compression_ratio": max(cr) if cr else None,
    }


def find_w16() -> str:
    env = os.environ.get("STARK_W16_CT2")
    for cand in ([env] if env else []) + list(DEFAULT_PATHS):
        if Path(cand, "model.bin").exists():
            return str(Path(cand).resolve())
    raise FileNotFoundError("W16 CT2 model not found; set STARK_W16_CT2 to the directory with model.bin")


def find_w17() -> str:
    """The W17 CT2 model: `$STARK_W17_CT2`, or the screen's conversion output. No default elsewhere."""
    env = os.environ.get("STARK_W17_CT2")
    for cand in ([env] if env else []) + [W17_DEFAULT_PATH]:
        if Path(cand, "model.bin").exists():
            return str(Path(cand).resolve())
    raise FileNotFoundError("W17 CT2 model not found; set STARK_W17_CT2 to the directory with model.bin")


class W16Control(SttCandidate):
    name = "w16-ct2"
    lock_entry = ""
    flash_attention = False

    def __init__(self) -> None:
        super().__init__()
        self.model = None
        self.path = ""

    @staticmethod
    def _find_model() -> str:
        return find_w16()

    def _load(self) -> None:
        from faster_whisper import WhisperModel

        self.path = self.opts.get("model_path") or self._find_model()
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
            segs = list(segs)
            self.extras.append(segment_stats(segs))
            texts.append(" ".join(s.text.strip() for s in segs).strip())
        return texts, [None] * len(paths)


class W17LiveControl(W16LiveControl):
    """W17 (LoRA on the turbo base, merged and converted with the W16 recipe) under the live decode of `w16-ct2-live`."""

    name = "w17-ct2-live"

    @staticmethod
    def _find_model() -> str:
        return find_w17()

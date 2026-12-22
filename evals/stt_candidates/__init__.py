"""STT screen candidates (Phase 2). Each adapter has `load(device, **opts)` and `transcribe(paths, lang)`.

Venv per stack (see scripts/cuda/make_stt_screen_venvs.sh):
  stark-hfasr   nemotron-3.5, cohere, cohere-nano, granite-2b, granite-nar
  stark-gemma-audio  gemma4-e2b-audio, gemma4-e4b-audio (stark-hfasr pins + pillow + torchvision: the Gemma 4
                processor loads image and video processors)
  stark-nemo    parakeet-v3, canary-v2, canary-v2-ast-es
  stark-cuda312 w16-ct2 (the control arm), w16-ct2-fa (the control with CT2 flash attention),
                w16-ct2-live, w17-ct2-live (live decode on the W16 / W17 CT2 model)
"""

from __future__ import annotations

from importlib import import_module

# name -> (module, class, constructor kwargs, venv)
CANDIDATES: dict[str, tuple[str, str, dict, str]] = {
    "w16-ct2": ("ct2_control", "W16Control", {}, "stark-cuda312"),
    "w16-ct2-fa": ("ct2_control", "W16ControlFA", {}, "stark-cuda312"),
    "w16-ct2-live": ("ct2_control", "W16LiveControl", {}, "stark-cuda312"),
    "w17-ct2-live": ("ct2_control", "W17LiveControl", {}, "stark-cuda312"),
    "nemotron-3.5": ("nemotron", "NemotronStreaming", {}, "stark-hfasr"),
    "cohere": ("cohere", "CohereTranscribe", {}, "stark-hfasr"),
    "cohere-nano": ("cohere", "CohereNano", {}, "stark-hfasr"),
    "granite-2b": ("granite", "GraniteSpeech", {}, "stark-hfasr"),
    "granite-nar": ("granite", "GraniteSpeechNAR", {}, "stark-hfasr"),
    "gemma4-e2b-audio": ("gemma_audio", "Gemma4E2BAudio", {}, "stark-gemma-audio"),
    "gemma4-e4b-audio": ("gemma_audio", "Gemma4E4BAudio", {}, "stark-gemma-audio"),
    "parakeet-v3": ("nemo", "Parakeet", {}, "stark-nemo"),
    "canary-v2": ("nemo", "Canary", {}, "stark-nemo"),
    "canary-v2-ast-es": ("nemo", "CanaryAst", {}, "stark-nemo"),
}


def get_candidate(name: str):
    if name not in CANDIDATES:
        raise KeyError(f"unknown candidate {name!r}; known: {', '.join(sorted(CANDIDATES))}")
    module, cls, kwargs, _venv = CANDIDATES[name]
    return getattr(import_module(f"{__name__}.{module}"), cls)(**kwargs)


def venv_of(name: str) -> str:
    return CANDIDATES[name][3]

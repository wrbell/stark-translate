"""FasterWhisperEngine seeds CTranslate2 sampling before each decode.

faster-whisper retries a weak T=0 decode at T=0.2..1.0 (sampling). Without a
seed the sampled text changes from run to run on the same audio.
"""

import sys
from unittest.mock import MagicMock

import numpy as np

import engines.cuda_engine as cuda_engine


def _engine(model):
    engine = cuda_engine.FasterWhisperEngine.__new__(cuda_engine.FasterWhisperEngine)
    engine._fallback_on_low_conf = False
    engine._hallucination_threshold = 2.4
    engine._model = model
    engine._loaded = True
    return engine


def test_seed_is_set_before_every_decode(monkeypatch):
    calls = []
    fake_ct2 = MagicMock(name="ctranslate2")
    fake_ct2.set_random_seed.side_effect = lambda seed: calls.append(("seed", seed))
    monkeypatch.setitem(sys.modules, "ctranslate2", fake_ct2)

    model = MagicMock()
    model.transcribe.side_effect = lambda *a, **k: calls.append(("decode", None)) or (iter([]), None)
    engine = _engine(model)
    audio = np.zeros(16000, dtype=np.float32)

    engine.transcribe(audio)
    engine.transcribe(audio)

    assert calls == [
        ("seed", cuda_engine.STT_SAMPLING_SEED),
        ("decode", None),
        ("seed", cuda_engine.STT_SAMPLING_SEED),
        ("decode", None),
    ]


def test_greedy_kwargs_are_unchanged(monkeypatch):
    """The seed must not change the decode arguments (T=0 output stays identical)."""
    monkeypatch.setitem(sys.modules, "ctranslate2", MagicMock())
    model = MagicMock()
    model.transcribe.return_value = (iter([]), None)
    _engine(model).transcribe(np.zeros(16000, dtype=np.float32), beam_size=1)
    kwargs = model.transcribe.call_args.kwargs
    assert "temperature" not in kwargs
    assert kwargs["beam_size"] == 1


def test_missing_ctranslate2_does_not_break_decode(monkeypatch):
    monkeypatch.setitem(sys.modules, "ctranslate2", None)  # import raises ImportError
    model = MagicMock()
    model.transcribe.return_value = (iter([]), None)
    result = _engine(model).transcribe(np.zeros(16000, dtype=np.float32))
    assert result.text == ""

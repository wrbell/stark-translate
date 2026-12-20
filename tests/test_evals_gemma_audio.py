"""Gemma 4 audio-input STT candidates. The model libraries are mocked; no model loads."""

from __future__ import annotations

import json
import sys
import types
from unittest.mock import MagicMock

import numpy as np
import pytest

from evals.stt_candidates import CANDIDATES, base, gemma_audio, get_candidate, venv_of

KEYS = {"gemma4-e2b-audio": "gemma-4-e2b-it", "gemma4-e4b-audio": "gemma-4-e4b-it"}
REVISIONS = {
    "gemma-4-e2b-it": "4adf15748de9e1a0097b6274cee9c15836c41c37",
    "gemma-4-e4b-it": "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
}


def test_candidates_are_registered_on_the_hfasr_venv():
    for name, key in KEYS.items():
        assert name in CANDIDATES and venv_of(name) == "stark-gemma-audio"
        cand = get_candidate(name)
        assert cand.name == name and cand.lock_entry == key


def test_lock_entries_are_pinned_to_the_cached_snapshots():
    lock = json.loads(base.LOCK_PATH.read_text())["models"]
    for key, rev in REVISIONS.items():
        e = lock[key]
        assert e["repo_id"] == "google/" + ("gemma-4-E2B-it" if "e2b" in key else "gemma-4-E4B-it")
        assert e["revision"] == rev and e["screen_only"] is True and e["required_for"] == []
        assert len(e["file_sha256"]["model.safetensors"]) == 64


def test_prompt_is_a_plain_transcription_request_per_language():
    en, es = gemma_audio.build_prompt("en"), gemma_audio.build_prompt("es")
    assert "English" in en and "Spanish" in es and en != es
    for p in (en, es):
        assert "translat" in p.lower()  # says: do not translate
        assert "only" in p.lower()
    with pytest.raises(ValueError):
        gemma_audio.build_prompt("fr")


@pytest.mark.parametrize(
    "raw, want",
    [
        ("hello there", "hello there"),
        ("<|channel>thought\n<channel|>hello there<turn|>", "hello there"),
        ("hello there<turn|><eos>", "hello there"),
        ("Here is the transcription:\n\nhello there", "hello there"),
        ("```\nhello there\n```", "hello there"),
        ("  hello  there \n", "hello  there"),
        ('She said "hi" to me', 'She said "hi" to me'),  # inner quotes stay
    ],
)
def test_strip_wrapper_is_deterministic_and_keeps_content(raw, want):
    assert gemma_audio.strip_wrapper(raw) == want


def test_split_waveform_never_exceeds_the_audio_tower_limit():
    sr = base.SAMPLE_RATE
    assert len(gemma_audio.split_waveform(np.zeros(sr * 30))) == 1
    parts = gemma_audio.split_waveform(np.zeros(sr * 65))
    assert [len(p) for p in parts] == [sr * 30, sr * 30, sr * 5]


def test_opts_are_validated_before_any_load():
    for bad in ({"ple_device": "tpu"}, {"max_new_tokens": 0}, {"max_new_tokens": "x"}):
        with pytest.raises(ValueError):
            gemma_audio.validate_opts(bad)
    gemma_audio.validate_opts({"ple_device": "cpu", "max_new_tokens": 448, "batch_size": 1})


def test_e4b_keeps_ple_on_cpu_by_default_and_e2b_on_gpu():
    assert gemma_audio.Gemma4E4BAudio().default_ple == "cpu"
    assert gemma_audio.Gemma4E2BAudio().default_ple == "gpu"


def _fakes(monkeypatch):
    torch = types.ModuleType("torch")
    torch.bfloat16, torch.float32 = "bf16", "f32"
    torch.inference_mode = lambda: MagicMock(__enter__=lambda s: None, __exit__=lambda s, *a: False)
    torch.from_numpy = lambda a: a
    monkeypatch.setitem(sys.modules, "torch", torch)
    proc, model = MagicMock(), MagicMock()
    proc.apply_chat_template.return_value = "PROMPT"
    inputs = MagicMock()
    inputs.to.return_value = inputs
    inputs.__getitem__.side_effect = lambda k: MagicMock(shape=(1, 7))
    proc.return_value = inputs
    out = MagicMock()
    out.__getitem__.side_effect = lambda k: "NEW"
    model.generate.return_value = out
    model.device = "cpu"
    proc.tokenizer.decode.return_value = "<|channel>thought\n<channel|>hola mundo<turn|>"
    tf = types.ModuleType("transformers")
    tf.AutoProcessor = MagicMock(from_pretrained=MagicMock(return_value=proc))
    seen = {}

    def from_pretrained(path, **kw):
        seen.update(kw, path=path)
        m = MagicMock()
        m.to.return_value = m
        m.eval.return_value = model
        return m

    tf.AutoModelForMultimodalLM = MagicMock(from_pretrained=from_pretrained)
    monkeypatch.setitem(sys.modules, "transformers", tf)
    monkeypatch.setattr(gemma_audio, "resolve_snapshot", lambda key, local_only=True: f"/snap/{key}")
    monkeypatch.setattr(gemma_audio, "load_audio_16k", lambda p: np.zeros(16000, dtype=np.float32))
    return proc, model, seen


def test_transcribe_uses_chat_template_without_thinking_and_greedy_decoding(monkeypatch):
    proc, model, seen = _fakes(monkeypatch)
    c = gemma_audio.Gemma4E2BAudio()
    c.load("cpu", max_new_tokens=100)
    assert seen["use_kernels"] is False and seen["path"] == "/snap/gemma-4-e2b-it"
    assert c.transcribe(["a.wav"], "es") == ["hola mundo"]
    tmpl = proc.apply_chat_template.call_args
    assert tmpl.kwargs["enable_thinking"] is False and tmpl.kwargs["add_generation_prompt"] is True
    content = tmpl.args[0][0]["content"]
    assert content[0]["type"] == "audio" and "Spanish" in content[1]["text"]
    gen = model.generate.call_args.kwargs
    assert gen["do_sample"] is False and gen["num_beams"] == 1 and gen["max_new_tokens"] == 100
    assert c.lang_ids == [None]
    assert c.decoding()["max_new_tokens"] == 100 and c.decoding()["beam"] == 1


def test_hub_kernels_are_switched_off(monkeypatch):
    monkeypatch.delenv("USE_HUB_KERNELS", raising=False)
    _fakes(monkeypatch)
    gemma_audio.Gemma4E2BAudio().load("cpu")
    assert __import__("os").environ["USE_HUB_KERNELS"] == "NO"

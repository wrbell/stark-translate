"""Tests for the STT screen adapters and runner. The model libraries are mocked; no model loads."""

from __future__ import annotations

import itertools
import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from evals import metrics_stream, run_stt_screen, schema
from evals.stt_candidates import CANDIDATES, base, cohere, ct2_control, get_candidate, granite, nemo, nemotron, venv_of


class FakeCandidate(base.SttCandidate):
    """A candidate that returns the file stem and records its batches."""

    name = "fake"
    supports_stream = True

    def __init__(self):
        super().__init__()
        self.batches = []

    def _load(self):
        pass

    def _transcribe(self, paths, lang):
        self.batches.append((list(paths), lang))
        return [f"{lang}:{p.rsplit('/', 1)[-1]}" for p in paths], ["en-US"] * len(paths)

    def transcribe_stream(self, path, chunk_ms, lang):
        ev = [
            {"event": "speech_start", "t_ms": 0.0},
            {"event": "partial", "t_ms": 500.0, "text": "a"},
            {"event": "speech_end", "t_ms": 900.0},
            {"event": "final", "t_ms": 1100.0, "text": "a b", "speech_end_to_final_ms": 200.0},
        ]
        return {"text": "a b", "events": ev}


class _FakeSoundfile(types.ModuleType):
    """conftest mocks soundfile; this fake stores arrays as .npy bytes behind the .wav name."""

    def write(self, path, data, sr):
        with open(path, "wb") as fh:
            np.save(fh, np.asarray(data))
        with open(str(path) + ".sr", "w") as fh:
            fh.write(str(sr))

    def _sr(self, path):
        with open(str(path) + ".sr") as fh:
            return int(fh.read())

    def read(self, path, dtype="float32", always_2d=False):
        with open(path, "rb") as fh:
            a = np.load(fh)
        return (a.reshape(len(a), -1) if always_2d else a), self._sr(path)

    def info(self, path):
        with open(path, "rb") as fh:
            a = np.load(fh)
        return types.SimpleNamespace(frames=len(a), samplerate=self._sr(path))


@pytest.fixture(autouse=True)
def fake_soundfile(monkeypatch):
    monkeypatch.setitem(sys.modules, "soundfile", _FakeSoundfile("soundfile"))


@pytest.fixture
def wavs(tmp_path):
    import soundfile as sf

    paths = []
    for i in range(5):
        p = tmp_path / f"c{i}.wav"
        sf.write(p, np.zeros(16000 * (i + 1), dtype="float32"), 16000)
        paths.append(str(p))
    return paths


# -- registry and base ---------------------------------------------------------------


def test_registry_builds_every_candidate_without_model_libraries():
    for name in CANDIDATES:
        cand = get_candidate(name)
        assert cand.name == name
        assert venv_of(name) in {"stark-hfasr", "stark-nemo", "stark-cuda312", "stark-gemma-audio"}
    with pytest.raises(KeyError):
        get_candidate("nope")


def test_every_screen_key_is_pinned_and_marked_screen_only():
    lock = json.loads((base.LOCK_PATH).read_text())["models"]
    for name in CANDIDATES:
        key = get_candidate(name).lock_entry
        if not key:
            continue  # the control is a local directory
        assert len(lock[key]["revision"]) == 40
        assert lock[key]["screen_only"] is True and lock[key]["required_for"] == []


def test_base_batches_and_checks_language():
    c = FakeCandidate()
    with pytest.raises(RuntimeError):
        c.transcribe(["a.wav"], "en")
    c.load("cpu", batch_size=2)
    out = c.transcribe(["/x/a.wav", "/x/b.wav", "/x/c.wav"], "es")
    assert out == ["es:a.wav", "es:b.wav", "es:c.wav"]
    assert [len(b[0]) for b in c.batches] == [2, 1]
    assert c.lang_ids == ["en-US"] * 3
    with pytest.raises(ValueError):
        c.transcribe(["/x/a.wav"], "de")


def test_base_rejects_wrong_output_count():
    class Bad(FakeCandidate):
        def _transcribe(self, paths, lang):
            return ["only one"], [None]

    c = Bad()
    c.load("cpu", batch_size=2)
    with pytest.raises(RuntimeError, match="outputs for 2 clips"):
        c.transcribe(["a", "b"], "en")


def test_load_audio_resamples_to_16k(tmp_path):
    import soundfile as sf

    p = tmp_path / "s.wav"
    sf.write(p, np.zeros((8000, 2), dtype="float32"), 8000)
    a = base.load_audio_16k(str(p))
    assert a.ndim == 1 and len(a) == 16000 and a.dtype == np.float32


# -- adapters with mocked libraries --------------------------------------------------


def _fake_torch():
    t = MagicMock()
    t.inference_mode.return_value.__enter__ = lambda s: None
    t.inference_mode.return_value.__exit__ = lambda s, *a: False
    return t


def test_cohere_passes_language_and_batch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch())
    tf = types.ModuleType("transformers")
    proc, model = MagicMock(), MagicMock()
    proc.apply_transcription_request.return_value.to.return_value = {"audio_chunk_index": [0, 1]}
    proc.decode.return_value = ["uno", "dos"]
    model.generate.return_value = "tokens"
    tf.AutoProcessor = MagicMock(from_pretrained=lambda p: proc)
    tf.AutoModelForSpeechSeq2Seq = MagicMock(
        from_pretrained=lambda p, dtype, **kw: MagicMock(to=lambda d: MagicMock(eval=lambda: model))
    )
    monkeypatch.setitem(sys.modules, "transformers", tf)
    monkeypatch.setattr(cohere, "resolve_snapshot", lambda key, local_only=True: f"/snap/{key}")
    c = cohere.CohereNano()
    assert c.lock_entry == "cohere-transcribe-2.0-nano"
    c.load("cpu", batch_size=2)
    assert c.transcribe(["a.wav", "b.wav"], "es") == ["uno", "dos"]
    assert proc.apply_transcription_request.call_args.kwargs["language"] == "es"
    assert c.lang_ids == [None, None]


def _cohere_fakes(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch())
    tf = types.ModuleType("transformers")
    proc, model = MagicMock(), MagicMock()
    proc.apply_transcription_request.return_value.to.return_value = {"audio_chunk_index": [0]}
    proc.decode.return_value = ["uno"]
    load_kw = {}

    def from_pretrained(path, **kw):
        load_kw.update(kw)
        return MagicMock(to=lambda d: MagicMock(eval=lambda: model))

    tf.AutoProcessor = MagicMock(from_pretrained=lambda p: proc)
    tf.AutoModelForSpeechSeq2Seq = MagicMock(from_pretrained=from_pretrained)
    tf.CompileConfig = lambda **kw: ("compile_config", kw)
    monkeypatch.setitem(sys.modules, "transformers", tf)
    monkeypatch.setattr(cohere, "resolve_snapshot", lambda key, local_only=True: f"/snap/{key}")
    return model, load_kw


def _cohere_run(monkeypatch, **opts):
    model, load_kw = _cohere_fakes(monkeypatch)
    c = cohere.CohereTranscribe()
    c.load("cpu", **opts)
    c.transcribe(["a.wav"], "en")
    return c, load_kw, model.generate.call_args.kwargs


def test_cohere_default_call_is_unchanged(monkeypatch):
    c, load_kw, gen = _cohere_run(monkeypatch)
    assert "attn_implementation" not in load_kw
    assert gen == {"audio_chunk_index": [0], "max_new_tokens": 448}
    assert c.decoding()["max_new_tokens"] == 448


def test_cohere_attn_only_passed_when_set(monkeypatch):
    c, load_kw, _ = _cohere_run(monkeypatch, attn="sdpa")
    assert load_kw["attn_implementation"] == "sdpa"
    assert c.decoding()["attn"] == "sdpa"


def test_cohere_static_cache_without_compile_disables_auto_compile(monkeypatch):
    c, _, gen = _cohere_run(monkeypatch, static_cache=True)
    assert gen["cache_implementation"] == "static"
    assert gen["disable_compile"] is True
    assert "compile_config" not in gen
    assert c.decoding()["static_cache"] is True


def test_cohere_compile_uses_mode_with_static_cache(monkeypatch):
    _, _, gen = _cohere_run(monkeypatch, static_cache=True, compile=True, compile_mode="max-autotune")
    assert gen["cache_implementation"] == "static"
    assert gen["compile_config"] == ("compile_config", {"mode": "max-autotune"})
    assert "disable_compile" not in gen


def test_cohere_compile_default_mode_and_requires_static_cache(monkeypatch):
    _, _, gen = _cohere_run(monkeypatch, static_cache=True, compile=True)
    assert gen["compile_config"] == ("compile_config", {"mode": "reduce-overhead"})
    model, _ = _cohere_fakes(monkeypatch)
    c = cohere.CohereTranscribe()
    with pytest.raises(ValueError, match="static_cache"):
        c.load("cpu", compile=True)


def test_cohere_bucket_lengths_and_padding_arithmetic():
    import numpy as np

    assert cohere.bucket_lengths(10.0) == [160000, 320000, 480000]
    assert len(cohere.bucket_lengths(1.0)) == 30
    assert len(cohere.pad_to_bucket(np.zeros(16000, np.float32), 1.0)) == 16000  # exact multiple
    assert len(cohere.pad_to_bucket(np.zeros(16001, np.float32), 1.0)) == 32000  # rounds up
    assert len(cohere.pad_to_bucket(np.zeros(100, np.float32), 4.0)) == 64000
    padded = cohere.pad_to_bucket(np.ones(16001, np.float32), 1.0)
    assert padded[:16001].min() == 1.0 and padded[16001:].max() == 0.0  # zeros on the right
    cap = np.ones(30 * 16000, np.float32)
    assert cohere.pad_to_bucket(cap, 1.0) is cap
    # 29 s is over the largest 4 s bucket (28 s): unchanged, and never padded past 30 s.
    long_clip = np.ones(29 * 16000, np.float32)
    assert cohere.pad_to_bucket(long_clip, 4.0) is long_clip
    over = np.ones(31 * 16000, np.float32)
    assert cohere.pad_to_bucket(over, 1.0) is over


def test_cohere_pad_bucket_feeds_padded_arrays(monkeypatch):
    import numpy as np

    monkeypatch.setattr(cohere, "load_audio_16k", lambda p: np.ones(20000, np.float32))
    model, _ = _cohere_fakes(monkeypatch)
    c = cohere.CohereTranscribe()
    c.load("cpu", pad_bucket_s=1.0)
    c.transcribe(["a.wav"], "en")
    proc = c.processor
    audio = proc.apply_transcription_request.call_args.args[0]
    assert len(audio) == 1 and len(audio[0]) == 32000
    assert c.decoding()["pad_bucket_s"] == 1.0
    assert "warmup_s" not in c.decoding()


def test_cohere_pad_bucket_option_validation(monkeypatch):
    _cohere_fakes(monkeypatch)
    for opts in (
        {"warmup_buckets": True},
        {"warmup_buckets": True, "pad_bucket_s": 1.0},
        {"warmup_buckets": True, "compile": True, "static_cache": True},
    ):
        with pytest.raises(ValueError, match="warmup_buckets"):
            cohere.CohereTranscribe().load("cpu", **opts)
    with pytest.raises(ValueError, match="pad_bucket_s"):
        cohere.CohereTranscribe().load("cpu", pad_bucket_s=0)


def test_cohere_warmup_runs_one_generate_per_bucket(monkeypatch):
    model, _ = _cohere_fakes(monkeypatch)
    c = cohere.CohereTranscribe()
    c.load("cpu", pad_bucket_s=5.0, compile=True, static_cache=True, warmup_buckets=True)
    sizes = [len(a[0]) for a in (x.args[0] for x in c.processor.apply_transcription_request.call_args_list)]
    assert sizes == [5 * 16000 * k for k in range(1, 7)]
    assert model.generate.call_count == 6
    d = c.decoding()
    assert d["warmup_n_buckets"] == 6 and d["warmup_s"] >= 0 and d["warmup_buckets"] is True


def _reuse_cohere(monkeypatch, **extra):
    monkeypatch.setattr(cohere, "load_audio_16k", lambda p: np.ones(20000, np.float32))
    model, _ = _cohere_fakes(monkeypatch)
    cache = MagicMock()
    shape = {"n": 100}
    inputs = {"audio_chunk_index": [0], "input_features": MagicMock(), "decoder_input_ids": MagicMock()}

    def to(*a, **k):
        inputs["input_features"].shape = (1, 80, shape["n"])
        inputs["decoder_input_ids"].shape = (1, 9)
        return inputs

    c = cohere.CohereTranscribe()
    c.load("cpu", static_cache=True, compile=True, pad_bucket_s=1.0, reuse_cache=True, **extra)
    c.processor.apply_transcription_request.return_value.to = to
    model.generate.side_effect = lambda **kw: (
        MagicMock(cache=cache, sequences="seq") if kw.get("return_dict_in_generate") else "seq"
    )
    return c, model, cache, shape


def test_cohere_reuse_cache_needs_static_cache_and_buckets(monkeypatch):
    _cohere_fakes(monkeypatch)
    for opts in (
        {"reuse_cache": True},
        {"reuse_cache": True, "static_cache": True},
        {"reuse_cache": True, "pad_bucket_s": 1.0},
    ):
        with pytest.raises(ValueError, match="reuse_cache"):
            cohere.CohereTranscribe().load("cpu", **opts)


def test_cohere_reuse_cache_passes_same_cache_and_resets(monkeypatch):
    c, model, cache, shape = _reuse_cohere(monkeypatch)
    c.transcribe(["a.wav"], "en")
    first = model.generate.call_args.kwargs
    assert first["return_dict_in_generate"] is True and first["cache_implementation"] == "static"
    cache.reset.assert_not_called()
    c.transcribe(["a.wav"], "en")
    second = model.generate.call_args.kwargs
    assert second["cache"] is cache and "cache_implementation" not in second
    assert "return_dict_in_generate" not in second and "compile_config" in second
    cache.reset.assert_called_once()
    shape["n"] = 200  # a new bucket gets its own cache
    c.transcribe(["a.wav"], "en")
    assert "cache" not in model.generate.call_args.kwargs
    assert c.decoding()["reuse_cache"] is True


def test_cohere_reuse_cache_resets_inside_inference_mode(monkeypatch):
    # The cache tensors are made under torch.inference_mode(); an in-place reset outside it raises in real torch.
    c, model, cache, _ = _reuse_cohere(monkeypatch)
    torch = sys.modules["torch"]
    state = {"on": False}

    def enter(s):
        state["on"] = True

    def leave(s, *a):
        state["on"] = False
        return False

    torch.inference_mode.return_value.__enter__ = enter
    torch.inference_mode.return_value.__exit__ = leave
    seen = []
    cache.reset.side_effect = lambda: seen.append(state["on"])
    c.transcribe(["a.wav"], "en")
    c.transcribe(["a.wav"], "en")
    assert seen == [True]


def test_cohere_reuse_cache_off_keeps_default_call(monkeypatch):
    c, _, gen = _cohere_run(monkeypatch, static_cache=True, compile=True)
    assert "cache" not in gen and "return_dict_in_generate" not in gen
    assert "reuse_cache" not in c.decoding()


def _fake_faster_whisper(seen):
    fw = types.ModuleType("faster_whisper")

    def whisper_model(path, **kw):
        seen.update(kw)
        return MagicMock()

    fw.WhisperModel = whisper_model
    return fw


@pytest.mark.parametrize(("name", "flash"), [("w16-ct2", False), ("w16-ct2-fa", True)])
def test_w16_flash_attention_arm_only_changes_the_attention_kernel(monkeypatch, name, flash):
    seen = {}
    monkeypatch.setitem(sys.modules, "faster_whisper", _fake_faster_whisper(seen))
    monkeypatch.setattr(ct2_control, "find_w16", lambda: "/w16")
    c = get_candidate(name)
    c.load("cuda")
    assert seen["flash_attention"] is flash
    assert seen["compute_type"] == "int8_float16" and seen["local_files_only"] is True
    assert c.describe()["flash_attention"] is flash
    assert c.decoding() == get_candidate("w16-ct2").decoding()
    assert venv_of(name) == "stark-cuda312"


def test_w16_live_control_uses_the_live_greedy_decode_and_sermon_prompt(monkeypatch):
    seen, calls = {}, []
    monkeypatch.setitem(sys.modules, "faster_whisper", _fake_faster_whisper(seen))
    monkeypatch.setattr(ct2_control, "find_w16", lambda: "/w16")
    monkeypatch.setattr(ct2_control, "load_audio_16k", lambda p: p)
    c = get_candidate("w16-ct2-live")
    c.load("cuda")

    def transcribe(audio, **kw):
        calls.append(kw)
        return [types.SimpleNamespace(text=" hola ")], None

    c.model = MagicMock(transcribe=transcribe)
    assert c.transcribe(["a.wav"], "es") == ["hola"]
    c.transcribe(["b.wav"], "en")
    es, en = calls
    assert es["beam_size"] == 1 and es["condition_on_previous_text"] is False
    assert es["initial_prompt"].startswith("Predicación") and en["initial_prompt"].startswith("Sermon at Stark Road")
    assert c.decoding()["beam"] == 1 and c.decoding()["initial_prompt"] == "dry_run_ab WHISPER_PROMPT_<lang>"
    assert get_candidate("w16-ct2").decoding()["beam"] == 5


def test_granite_nar_falls_back_to_sdpa_without_flash_attn(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch())
    tf = types.ModuleType("transformers")
    seen = {}

    def from_pretrained(path, **kw):
        seen.update(kw)
        return MagicMock(to=lambda d: MagicMock(eval=lambda: MagicMock()))

    tf.AutoModel = MagicMock(from_pretrained=from_pretrained)
    tf.AutoProcessor = MagicMock(from_pretrained=lambda p, **kw: MagicMock())
    monkeypatch.setitem(sys.modules, "transformers", tf)
    monkeypatch.setattr(granite, "resolve_snapshot", lambda key, local_only=True: "/snap")
    monkeypatch.setattr(granite, "_has_flash_attn", lambda: False)
    c = granite.GraniteSpeechNAR()
    c.load("cpu")
    assert seen["attn_implementation"] == "sdpa" and seen["trust_remote_code"] is True
    assert c.describe()["attn"] == "sdpa"


def test_nemo_texts_handles_every_return_shape():
    hyp = types.SimpleNamespace(text="hello")
    assert nemo.nemo_texts(["a", "b"]) == ["a", "b"]
    assert nemo.nemo_texts([hyp]) == ["hello"]
    assert nemo.nemo_texts(([hyp], None)) == ["hello"]


class _Tensor:
    """Records `.to(device)` calls."""

    def __init__(self, device="cuda"):
        self.device = device

    def to(self, device):
        return _Tensor(device)


class _Preproc:
    """A module stub with torch-style hook registration; `__call__` runs hooks around `forward`."""

    def __init__(self):
        self.pre, self.post, self.moved = [], [], None

    def to(self, device):
        self.moved = device
        return self

    def register_forward_pre_hook(self, fn, with_kwargs=False):
        assert with_kwargs
        self.pre.append(fn)

    def register_forward_hook(self, fn):
        self.post.append(fn)

    def __call__(self, *args, **kwargs):
        for fn in self.pre:
            args, kwargs = fn(self, args, kwargs)
        self.seen = (args, kwargs)
        out = (_Tensor("cpu"), _Tensor("cpu"))
        for fn in self.post:
            out = fn(self, args, out)
        return out


def test_nemo_cpu_preprocessor_runs_features_on_cpu_and_returns_them_on_the_device():
    pre = _Preproc()
    nemo.run_preprocessor_on_cpu(pre, "cuda")
    assert pre.moved == "cpu"
    out = pre(input_signal=_Tensor("cuda"), length=_Tensor("cuda"))
    kwargs = pre.seen[1]
    assert kwargs["input_signal"].device == "cpu" and kwargs["length"].device == "cpu"
    assert [o.device for o in out] == ["cuda", "cuda"]


def test_nemo_cpu_preprocessor_option_default_on_and_switchable(monkeypatch):
    calls = []
    monkeypatch.setattr(nemo, "run_preprocessor_on_cpu", lambda m, d: calls.append(d))
    monkeypatch.setattr(nemo, "disable_expandable_segments", lambda: None)
    for opts, expect in (({}, ["cuda"]), ({"cpu_preprocessor": False}, []), ({"cpu_preprocessor": True}, ["cuda"])):
        calls.clear()
        c = nemo.Parakeet()
        c.device, c.opts, c.model = "cuda", opts, MagicMock()
        c._after_restore()
        assert calls == expect


def test_nemo_cpu_restore_loads_on_cpu_then_moves_and_is_switchable(monkeypatch):
    calls = []
    fake_asr = MagicMock()
    fake_asr.models.ASRModel.restore_from.side_effect = lambda path, map_location: (
        calls.append(map_location) or MagicMock()
    )
    collections = MagicMock(asr=fake_asr)  # `import a.b.c as x` reads the attribute chain
    monkeypatch.setitem(sys.modules, "nemo", MagicMock(collections=collections))
    monkeypatch.setitem(sys.modules, "nemo.collections", collections)
    monkeypatch.setitem(sys.modules, "nemo.collections.asr", fake_asr)
    monkeypatch.setattr(nemo, "resolve_snapshot", lambda *a, **k: "/x")
    monkeypatch.setattr(nemo.Path, "glob", lambda self, pat: [Path("/x/m.nemo")])
    monkeypatch.setattr(nemo._NemoBase, "_after_restore", lambda self: None)
    for opts, expect in (({}, "cpu"), ({"cpu_restore": True}, "cpu"), ({"cpu_restore": False}, "cuda")):
        calls.clear()
        c = nemo.Parakeet()
        c.device, c.opts = "cuda", opts
        c._load()
        assert calls == [expect]
        assert c.model.to.call_args.args == ("cuda",)
        assert c.describe()["cpu_restore"] is opts.get("cpu_restore", True)


def test_nemo_subsampling_chunking_default_on_and_switchable():
    for opts, expect in (({}, [1]), ({"subsampling_chunking": False}, []), ({"subsampling_chunking": 0}, []),
                       ({"subsampling_chunking": True}, [1]), ({"subsampling_chunking": 4}, [4])):  # fmt: skip
        c = nemo.Parakeet()
        c.device, c.opts, c.model = "cpu", {"cpu_preprocessor": False, **opts}, MagicMock()
        c._after_restore()
        got = [call.args[0] for call in c.model.change_subsampling_conv_chunking_factor.call_args_list]
        assert got == expect


def test_nemo_subsampling_chunking_skips_a_model_without_the_method():
    c = nemo.Parakeet()
    c.device, c.opts, c.model = "cpu", {"cpu_preprocessor": False}, types.SimpleNamespace()
    c._after_restore()  # no AttributeError


def test_nemo_batch_size_option_splits_a_batch():
    c = nemo.Parakeet()
    c.model = MagicMock()
    c.model.transcribe.side_effect = lambda paths, **kw: [f"t-{p}" for p in paths]
    c.loaded, c.opts = True, {"batch_size": 5, "nemo_batch_size": 2}
    assert c.transcribe(list("abcde"), "en") == [f"t-{x}" for x in "abcde"]
    sizes = [(len(call.args[0]), call.kwargs["batch_size"]) for call in c.model.transcribe.call_args_list]
    assert sizes == [(5, 2)]


def test_canary_sends_source_and_target_language():
    c = nemo.Canary()
    c.model = MagicMock()
    c.model.transcribe.return_value = [types.SimpleNamespace(text=" hola ")]
    c.loaded = True
    c.opts = {}
    assert c.transcribe(["a.wav"], "es") == ["hola"]
    kw = c.model.transcribe.call_args.kwargs
    assert kw["source_lang"] == "es" and kw["target_lang"] == "es"


# -- nemotron: language tag and live-stream events -----------------------------------


def test_split_lang_tag():
    assert nemotron.split_lang_tag("Hola amigos. <es-ES>") == ("Hola amigos.", "es-ES")
    assert nemotron.split_lang_tag("Plain text.") == ("Plain text.", None)


def test_stream_events_replay_a_live_clock():
    chunks = [
        {"ready_ms": 160, "compute_ms": 20, "text": ""},
        {"ready_ms": 320, "compute_ms": 20, "text": "hello"},
        {"ready_ms": 480, "compute_ms": 20, "text": "hello"},
        {"ready_ms": 640, "compute_ms": 20, "text": "hello world"},
    ]
    events, final_ms = nemotron.build_events(600, chunks)
    kinds = [e["event"] for e in events]
    assert kinds == ["speech_start", "partial", "partial", "speech_end", "final"]
    assert [e["t_ms"] for e in events if e["event"] == "partial"] == [340.0, 620.0]  # chunk 4 waits for the clip end
    assert final_ms == 620.0 and events[-1]["speech_end_to_final_ms"] == 20.0
    m = metrics_stream.stream_metrics([{**e, "utterance_id": "u"} for e in events])
    assert m["time_to_first_partial_ms"]["p50"] == 340.0
    assert m["final_latency_ms"]["p50"] == 20.0
    assert m["partial_stability"] == 1.0  # append-only text never revises


def test_stream_clock_falls_behind_when_compute_is_slower_than_audio():
    chunks = [{"ready_ms": 100 * (i + 1), "compute_ms": 150, "text": "w" * (i + 1)} for i in range(4)]
    _, final_ms = nemotron.build_events(400, chunks)
    assert final_ms == 700.0  # 100 ms wait, then 4 x 150 ms with no idle gap: behind the audio (400 ms)


def test_stream_events_flag_a_revision_as_flicker():
    chunks = [
        {"ready_ms": 100, "compute_ms": 1, "text": "the cat"},
        {"ready_ms": 200, "compute_ms": 1, "text": "the hat sat"},
        {"ready_ms": 300, "compute_ms": 1, "text": "the hat sat down"},
    ]
    events, _ = nemotron.build_events(300, chunks)
    m = metrics_stream.stream_metrics([{**e, "utterance_id": "u"} for e in events])
    assert m["partial_stability"] < 1.0 and m["flicker_per_s"] > 0


def test_nemotron_chunk_sizes_match_the_model_card():
    assert nemotron.LOOKAHEAD == {80: 0, 320: 3, 560: 6, 1120: 13}
    assert all((r + 1) * 80 == ms for ms, r in nemotron.LOOKAHEAD.items())


def test_stream_window_is_never_empty_or_short():
    audio = np.arange(1000, dtype=np.float32) + 1
    # 80 ms chunk: the second window starts at frame 1 * 160 - 256 < 0 (the failing run, an empty slice)
    w = nemotron.stream_window(audio, 160 - 256, 1680)
    assert w.shape == (1680,) and w.dtype == np.float32
    assert not w[:96].any() and w[96] == 1.0  # left side zero-padded like the center=True pad
    tail = nemotron.stream_window(audio, 900, 1680)  # runs past the end: right side zero-padded
    assert tail.shape == (1680,) and tail[0] == 901.0 and not tail[100:].any()
    beyond = nemotron.stream_window(audio, 5000, 400)  # fully outside: still a full window of zeros
    assert beyond.shape == (400,) and not beyond.any()


def test_stream_starts_cover_the_clip_without_an_empty_chunk():
    # right context 0: first chunk 1 frame; next windows start at frame * hop - n_fft // 2
    starts = list(
        nemotron.stream_starts(n_samples=4000, frames_first=1, frames_chunk=8, hop=160, n_fft=512, chunk_samples=1680)
    )
    assert starts[0] == 160 - 256
    assert all(b - a == 8 * 160 for a, b in itertools.pairwise(starts))
    assert starts[-1] + 1680 >= 4000  # the last window reaches the clip end
    assert starts[-1] - 8 * 160 + 1680 < 4000  # and no extra all-padding window follows


# -- runner ----------------------------------------------------------------------------


def _write_set(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def test_load_rows_reads_schema_and_simple_rows(tmp_path):
    p = tmp_path / "s.jsonl"
    _write_set(
        p,
        [
            {"id": "a", "stratum": "x", "src": "/a.wav", "refs": ["hello"], "lang_pair": "en-es", "group": "g"},
            {"id": "b", "audio": "/b.wav", "ref": "hola", "lang": "es", "group": "h"},
        ],
    )
    rows = run_stt_screen.load_rows(p)
    assert [(r["id"], r["lang"], r["ref"], r["audio"]) for r in rows] == [
        ("a", "en", "hello", "/a.wav"),
        ("b", "es", "hola", "/b.wav"),
    ]


def test_load_rows_rejects_duplicate_ids_and_missing_fields(tmp_path):
    p = tmp_path / "d.jsonl"
    _write_set(p, [{"id": "a", "audio": "/a", "lang": "en"}, {"id": "a", "audio": "/b", "lang": "en"}])
    with pytest.raises(run_stt_screen.SetError, match="duplicate"):
        run_stt_screen.load_rows(p)
    _write_set(p, [{"id": "a", "lang": "en"}])
    with pytest.raises(run_stt_screen.SetError, match="need id"):
        run_stt_screen.load_rows(p)


def test_runner_on_a_fake_adapter_writes_scoreable_outputs(tmp_path, wavs, monkeypatch):
    rows = [
        {"id": f"r{i}", "stratum": "chunk", "src": w, "refs": [f"ref {i}"], "lang_pair": "en-es", "group": f"g{i % 2}"}
        for i, w in enumerate(wavs)
    ]
    data = tmp_path / "set.jsonl"
    _write_set(data, rows)
    fake = FakeCandidate()
    monkeypatch.setattr("evals.stt_candidates.get_candidate", lambda name: fake)
    out = tmp_path / "out"
    rc = run_stt_screen.main(
        [
            "--candidate",
            "fake",
            "--set",
            str(data),
            "--out",
            str(out),
            "--device",
            "cpu",
            "--batch-size",
            "2",
            "--stride",
            "2",
            "--stream-ms",
            "160",
            "--stream-limit",
            "2",
        ]
    )
    assert rc == 0
    tag = "fake__set"
    used = schema.load_dataset(out / f"{tag}.set.jsonl")  # rows 0, 2, 4
    assert [s.id for s in used] == ["r0", "r2", "r4"]
    outputs = schema.load_outputs(out / f"{tag}.jsonl")
    assert set(outputs) == {"r0", "r2", "r4"} and outputs["r2"] == "en:c2.wav"
    summary = json.loads((out / f"{tag}.summary.json").read_text())
    assert summary["n"] == 3 and summary["audio_s"] == 1 + 3 + 5
    assert summary["rtf"] >= 0 and summary["batch_size"] == 2 and "vram" in summary
    assert summary["lang_id"] == {"n": 3, "accuracy": 1.0}
    clips = [json.loads(line) for line in (out / f"{tag}.clips.jsonl").read_text().splitlines()]
    assert all(c["batch_latency_ms"] >= 0 and "hyp" not in c for c in clips)
    ev = [json.loads(line) for line in (out / f"{tag}@160ms.events.jsonl").read_text().splitlines()]
    assert {e["utterance_id"] for e in ev} == {"r0", "r2"}
    assert metrics_stream.stream_metrics(ev)["utterances"] == 2


def test_runner_refuses_streaming_for_a_candidate_that_does_not_stream(tmp_path, wavs, monkeypatch):
    class NoStream(FakeCandidate):
        supports_stream = False

    data = tmp_path / "s.jsonl"
    _write_set(data, [{"id": "a", "audio": wavs[0], "ref": "x", "lang": "en"}])
    monkeypatch.setattr("evals.stt_candidates.get_candidate", lambda name: NoStream())
    with pytest.raises(SystemExit):
        run_stt_screen.main(
            [
                "--candidate",
                "x",
                "--set",
                str(data),
                "--out",
                str(tmp_path / "o"),
                "--device",
                "cpu",
                "--stream-ms",
                "160",
            ]
        )


def test_vram_peak_uses_the_sampler_and_survives_without_one():
    class S:
        def __init__(self, interval_s):
            pass

        def start(self):
            pass

        def stop(self):
            return {"max_mib": 4096, "n_samples": 3}

    with run_stt_screen.VramPeak(sampler_cls=S, used_fn=lambda: 1000) as v:
        pass
    assert v.result["max_mib"] == 4096 and v.result["available"] is True
    assert v.result["baseline_mib"] == 1000 and v.result["delta_mib"] == 3096


def test_percentile_and_lang_id_accuracy():
    assert run_stt_screen._pct([1, 2, 3, 4, 5], 50) == 3
    assert run_stt_screen._pct([], 50) is None
    recs = [{"lang": "en", "lang_id": "en-US"}, {"lang": "en", "lang_id": "es-ES"}, {"lang": "es", "lang_id": None}]
    assert run_stt_screen.lang_id_accuracy(recs) == {"n": 2, "accuracy": 0.5}


def test_nemo_expandable_segments_off_by_default_on_cuda(monkeypatch):
    calls = []
    monkeypatch.setattr(nemo, "disable_expandable_segments", lambda: calls.append("off"))
    monkeypatch.setattr(nemo, "run_preprocessor_on_cpu", lambda m, d: None)
    for device, opts, expect in (("cuda", {}, ["off"]), ("cuda", {"expandable_segments": True}, []), ("cpu", {}, [])):
        calls.clear()
        c = nemo.Parakeet()
        c.device, c.opts, c.model = device, opts, MagicMock()
        c._after_restore()
        assert calls == expect
        assert c.describe()["expandable_segments"] == bool(opts.get("expandable_segments", False))


def test_disable_expandable_segments_stops_nemo_turning_them_on():
    calls = []
    dl = types.SimpleNamespace(maybe_set_cuda_expandable_segments=lambda enabled: calls.append("nemo"))
    torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(memory=types.SimpleNamespace(_set_allocator_settings=calls.append))
    )
    nemo.disable_expandable_segments(dl, torch)
    dl.maybe_set_cuda_expandable_segments(enabled=True)
    assert calls == ["expandable_segments:False"]


def test_nemo_cuda_graphs_off_by_default_on_cuda(monkeypatch):
    monkeypatch.setattr(nemo, "disable_expandable_segments", lambda: None)
    monkeypatch.setattr(nemo, "run_preprocessor_on_cpu", lambda m, d: None)
    for device, opts, calls in (("cuda", {}, 1), ("cuda", {"cuda_graphs": True}, 0), ("cpu", {}, 0)):
        c = nemo.Parakeet()
        c.device, c.opts, c.model = device, opts, MagicMock()
        c._after_restore()
        assert c.model.disable_cuda_graphs.call_count == calls
        assert c.describe()["cuda_graphs"] == bool(opts.get("cuda_graphs", False))


def test_cohere_load_turns_off_hub_kernels(monkeypatch):
    # transformers 5.27 enables hub kernels by default when `kernels` is installed: no unpinned downloads.
    _, load_kw, _ = _cohere_run(monkeypatch)
    assert load_kw.get("use_kernels") is False


def test_resolve_snapshot_asks_only_for_the_locked_files(monkeypatch, tmp_path):
    # Job 130: snapshot_download(local_files_only=True) refused a cache that held every required file but not
    # README.md/.gitattributes. Only the files the lock entry names are required.
    lock = tmp_path / "models.lock.json"
    entry = {"repo_id": "org/m", "revision": "abc", "required_files": ["config.json", "model.safetensors"]}
    lock.write_text(json.dumps({"models": {"m": entry, "bare": {"repo_id": "org/b", "revision": "def"}}}))
    monkeypatch.setattr(base, "LOCK_PATH", lock)
    calls = []
    hub = types.ModuleType("huggingface_hub")
    hub.snapshot_download = lambda repo_id, **kw: calls.append((repo_id, kw)) or str(tmp_path)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    base.resolve_snapshot("m")
    assert calls[-1] == (
        "org/m",
        {"revision": "abc", "local_files_only": True, "allow_patterns": ["config.json", "model.safetensors"]},
    )
    base.resolve_snapshot("bare")
    assert calls[-1] == ("org/b", {"revision": "def", "local_files_only": True})


def test_canary_ast_translates_english_speech_to_spanish_text():
    c = get_candidate("canary-v2-ast-es")
    assert isinstance(c, nemo.CanaryAst) and venv_of("canary-v2-ast-es") == "stark-nemo"
    assert c.lock_entry == "canary-1b-v2"
    c.model = MagicMock()
    c.model.transcribe.return_value = [types.SimpleNamespace(text=" hola ")]
    c.loaded, c.opts = True, {}
    assert c.transcribe(["a.wav"], "en") == ["hola"]
    kw = c.model.transcribe.call_args.kwargs
    assert kw["source_lang"] == "en" and kw["target_lang"] == "es"
    assert c.describe()["target_lang"] == "es"


def test_canary_asr_candidate_is_unchanged_by_the_ast_mode():
    assert nemo.Canary.name == "canary-v2" and "target_lang" not in nemo.Canary().describe()


def test_w17_live_control_is_the_w16_live_decode_on_the_w17_model(monkeypatch, tmp_path):
    (tmp_path / "model.bin").write_bytes(b"x")
    monkeypatch.setenv("STARK_W17_CT2", str(tmp_path))
    monkeypatch.setattr(ct2_control, "find_w16", lambda: "/w16")
    seen = {}
    monkeypatch.setitem(sys.modules, "faster_whisper", _fake_faster_whisper(seen))
    c = get_candidate("w17-ct2-live")
    c.load("cuda")
    assert c.path == str(tmp_path.resolve()) and c.name == "w17-ct2-live" and venv_of(c.name) == "stark-cuda312"
    assert c.decoding() == get_candidate("w16-ct2-live").decoding() and c.beam == 1
    w16 = get_candidate("w16-ct2-live")
    w16.load("cuda")
    assert w16.path == "/w16"  # the control still resolves through find_w16
    monkeypatch.setenv("STARK_W17_CT2", str(tmp_path / "missing"))
    monkeypatch.setattr(ct2_control, "W17_DEFAULT_PATH", str(tmp_path / "also-missing"))
    with pytest.raises(FileNotFoundError):
        ct2_control.find_w17()

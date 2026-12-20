"""A translation failure must not reach a display as caption text."""

from types import SimpleNamespace

import dry_run_ab as d
from engines.base import TranslationResult


def _engine(result):
    return SimpleNamespace(translate_streaming=lambda *a, **k: result, translate=lambda *a, **k: result)


def test_stream_wrapper_returns_empty_text_and_records_error():
    d._translation_errors.clear()
    eng = _engine(TranslationResult(text="", latency_ms=0.0, error="unreachable"))
    text, lat, tps = d.translate_cuda_gemma_streaming(eng, "hello", 7)
    assert text == ""
    assert d._translation_errors[7] == "unreachable"


def test_stream_wrapper_normal_result_unchanged():
    d._translation_errors.clear()
    eng = _engine(TranslationResult(text="hola", latency_ms=5.0, tokens_per_second=2.0))
    assert d.translate_cuda_gemma_streaming(eng, "hello", 8) == ("hola", 5.0, 2.0)
    assert d._translation_errors == {}


def test_model_b_error_is_empty():
    eng = _engine(TranslationResult(text="", latency_ms=0.0, error="no_choices"))
    assert d._translate_cuda_b(eng, "hello")[0] == ""


def test_final_payload_fields_for_error_and_success():
    d._translation_errors.clear()
    d._translation_errors[3] = "unreachable"
    payload = {"chunk_id": 3, "spanish_a": ""}
    gen = d._apply_translation_error(payload, {})
    assert payload["translation_error"] == "unreachable"
    assert gen["finish_reason_a"] == "translation_error"
    assert 3 not in d._translation_errors
    ok = {"chunk_id": 4, "spanish_a": "hola"}
    assert d._apply_translation_error(ok, {"x": 1}) == {"x": 1}
    assert "translation_error" not in ok

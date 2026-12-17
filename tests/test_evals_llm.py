"""Tests for evals.llm. subprocess.run is mocked. No real CLI calls."""

import json
import subprocess
from types import SimpleNamespace

import pytest

from evals import llm

SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}
BSCHEMA = {"type": "object", "required": ["results"]}


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("STARK_LLM_JUDGE_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("STARK_LLM_JUDGE_LOG", str(tmp_path / "log.jsonl"))
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)


def ok(payload, structured=True, tokens=100):
    env_ = {"status": "SUCCESS", "response": json.dumps(payload), "usage": {"total_tokens": tokens}}
    if structured:
        env_["structured_output"] = payload
    return SimpleNamespace(returncode=0, stdout=json.dumps(env_), stderr="")


def patch_run(monkeypatch, fn):
    calls = []

    def run(argv, **kw):
        calls.append((argv, kw))
        return fn(argv, kw, len(calls))

    monkeypatch.setattr(llm.subprocess, "run", run)
    return calls


def test_alias_map(monkeypatch):
    assert llm.resolve_model("hydrogen") == ("agy", "Gemini 4 Hydrogen (Medium)")
    assert llm.resolve_model("neon-high") == ("agy", "Gemini 4 Neon (High)")
    assert llm.resolve_model("codex")[0] == "codex"
    assert llm.resolve_model("claude")[0] == "claude"
    monkeypatch.setenv("STARK_LLM_JUDGE_HYDROGEN_MODEL", "Gemini 4 Hydrogen (XHigh)")
    assert llm.resolve_model("hydrogen")[1] == "Gemini 4 Hydrogen (XHigh)"
    with pytest.raises(ValueError):
        llm.resolve_model("bogus")


def test_call_shape_and_cache(monkeypatch):
    calls = patch_run(monkeypatch, lambda a, k, n: ok({"a": 1}))
    assert llm.complete_json("hydrogen-low", "p", SCHEMA) == {"a": 1}
    argv, kw = calls[0]
    assert argv[argv.index("--model") + 1] == "Gemini 4 Hydrogen (Low)"
    assert "--sandbox" in argv and "--json-schema" in argv
    assert isinstance(argv, list) and "shell" not in kw
    assert kw["cwd"] != "." and kw["timeout"] > 0
    assert llm.complete_json("hydrogen-low", "p", SCHEMA) == {"a": 1}
    assert len(calls) == 1  # second call hit the cache
    llm.complete_json("hydrogen-low", "p", SCHEMA, cache=False)
    assert len(calls) == 2
    s = llm.summarize_log()["Gemini 4 Hydrogen (Low)"]
    assert s["calls"] == 3 and s["hits"] == 1 and s["tokens"] == 200
    assert s["hit_rate"] == pytest.approx(1 / 3)


def test_cache_key_differs():
    k = llm.cache_key
    assert k("agy", "m", "p", {}) != k("agy", "m2", "p", {})
    assert k("agy", "m", "p", {}) != k("codex", "m", "p", {})
    assert k("agy", "m", "p", {}) != k("agy", "m", "p2", {})


def test_falls_back_to_response_text(monkeypatch):
    patch_run(monkeypatch, lambda a, k, n: ok({"a": 2}, structured=False))
    assert llm.complete_json("neon", "p", SCHEMA)["a"] == 2


def test_retry_on_error_then_success(monkeypatch):
    def fn(a, k, n):
        if n == 1:
            return SimpleNamespace(returncode=0, stdout='{"status":"ERROR","error":"boom"}', stderr="")
        if n == 2:
            raise subprocess.TimeoutExpired(a, 1)
        return ok({"a": 3})

    calls = patch_run(monkeypatch, fn)
    assert llm.complete_json("hydrogen", "p", SCHEMA)["a"] == 3
    assert len(calls) == 3
    assert llm.summarize_log()["Gemini 4 Hydrogen (Medium)"]["errors"] == 2


def test_gives_up_after_three(monkeypatch):
    calls = patch_run(monkeypatch, lambda a, k, n: SimpleNamespace(returncode=0, stdout="not json", stderr=""))
    with pytest.raises(llm.JudgeError):
        llm.complete_json("hydrogen", "p", SCHEMA)
    assert len(calls) == 3


def test_schema_enforced(monkeypatch):
    patch_run(monkeypatch, lambda a, k, n: ok({"b": 1}))
    with pytest.raises(llm.JudgeError):
        llm.complete_json("hydrogen", "p", SCHEMA)


def test_batch_order_and_chunks(monkeypatch):
    def fn(argv, kw, n):
        ids = json.loads(argv[argv.index("-p") + 1])
        return ok({"results": [i * 10 for i in ids]})

    calls = patch_run(monkeypatch, fn)
    out = llm.batch_json("hydrogen", list(range(7)), json.dumps, BSCHEMA, batch_size=3, max_workers=2)
    assert out == [i * 10 for i in range(7)]
    assert len(calls) == 3


def test_batch_splits_failed_batch(monkeypatch):
    def fn(argv, kw, n):
        ids = json.loads(argv[argv.index("-p") + 1])
        if len(ids) > 2:  # large batches return a short list
            return ok({"results": ids[:-1]})
        return ok({"results": ids})

    patch_run(monkeypatch, fn)
    out = llm.batch_json("hydrogen", list(range(8)), json.dumps, BSCHEMA, batch_size=8, max_workers=1)
    assert out == list(range(8))


def test_codex_and_claude_argv(monkeypatch):
    def fn(argv, kw, n):
        if argv[0] == "codex":
            out = argv[argv.index("-o") + 1]
            open(out, "w").write('{"a": 4}')
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(returncode=0, stdout=json.dumps({"result": '{"a": 5}', "usage": {}}), stderr="")

    calls = patch_run(monkeypatch, fn)
    assert llm.complete_json("codex", "p", SCHEMA)["a"] == 4
    assert llm.complete_json("claude", "p", SCHEMA)["a"] == 5
    assert "--output-schema" in calls[0][0] and "read-only" in calls[0][0]
    assert "--json-schema" in calls[1][0]


def test_codex_schema_is_strict_and_stdin_closed(monkeypatch):
    seen = {}

    def fn(argv, kw, n):
        if argv[0] == "codex":
            seen["schema"] = json.loads(open(argv[argv.index("--output-schema") + 1]).read())
            seen["stdin"] = kw.get("stdin")
            open(argv[argv.index("-o") + 1], "w").write('{"a": 4}')
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    patch_run(monkeypatch, fn)
    schema = {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "string"}}, "required": ["a"]}
    assert llm.complete_json("codex", "p2", schema)["a"] == 4
    assert seen["schema"]["required"] == ["a", "b"]
    assert seen["schema"]["additionalProperties"] is False
    assert seen["stdin"] == subprocess.DEVNULL


def test_terra_alias_passes_model_effort_and_counts_tokens(monkeypatch):
    usage = json.dumps({"type": "turn.completed", "usage": {"input_tokens": 100, "output_tokens": 7}})

    def fn(argv, kw, n):
        open(argv[argv.index("-o") + 1], "w").write('{"a": 4}')
        return SimpleNamespace(returncode=0, stdout='{"type":"turn.started"}\n' + usage + "\n", stderr="")

    calls = patch_run(monkeypatch, fn)
    assert llm.complete_json("terra", "pt", SCHEMA)["a"] == 4
    assert llm.complete_json("terra-high", "pt", SCHEMA)["a"] == 4
    a, b = calls[0][0], calls[1][0]
    assert a[a.index("-m") + 1] == "gpt-6.1-terra" and 'model_reasoning_effort="medium"' in a
    assert b[b.index("-m") + 1] == "gpt-6.1-terra" and 'model_reasoning_effort="high"' in b
    assert "--json" in a
    s = llm.summarize_log()
    assert s["gpt-6.1-terra:medium"]["tokens"] == 107 and s["gpt-6.1-terra:high"]["tokens"] == 107
    # the plain codex alias is unchanged: no model, no effort
    calls2 = patch_run(monkeypatch, fn)
    llm.complete_json("codex", "pc", SCHEMA)
    assert "-m" not in calls2[0][0] and "-c" not in calls2[0][0]

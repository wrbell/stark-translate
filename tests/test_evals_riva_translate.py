"""Tests for evals/mt_candidates/riva_translate.py. The server is a fake: no model, no GPU."""

import json
import os
from pathlib import Path

import pytest

from evals import schema
from evals.mt_candidates import riva_translate as rt

LOCK = Path(__file__).resolve().parents[1] / "models.lock.json"


def test_card_prompt_both_directions():
    assert rt.build_prompt("Hello.", "en", "es") == (
        "<s>System\n</s>\n<s>User\nTranslate this into European Spanish: Hello.</s>\n<s>Assistant\n"
    )
    assert rt.build_prompt("  Dios es amor. ", "es", "en") == (
        "<s>System\n</s>\n<s>User\nTranslate this into English: Dios es amor.</s>\n<s>Assistant\n"
    )


def test_us_variant_and_tags():
    assert rt.lang_tag("en", "es") == "en-es" and rt.lang_tag("es", "en") == "es-en"
    assert rt.lang_tag("en", "es", "us") == "en-es-us" and rt.lang_tag("es", "en", "us") == "es-us-en"
    assert "Latin American Spanish: Hola" in rt.build_prompt("Hola", "en", "es", "us")
    with pytest.raises(ValueError):
        rt.lang_tag("en", "fr")
    with pytest.raises(ValueError):
        rt.lang_tag("en", "es", "mx")


def test_legacy_prompt_both_directions():
    assert rt.build_prompt("Hello.", "en", "es", style="legacy") == (
        "<s>System\nYou are an expert at translating text from English to European Spanish.</s>\n"
        "<s>User\nHello.</s>\n<s>Assistant\n"
    )
    assert rt.build_prompt("Hola.", "es", "en", "us", "legacy").startswith(
        "<s>System\nYou are an expert at translating text from Latin American Spanish to English.</s>\n"
    )
    with pytest.raises(ValueError):
        rt.build_prompt("x", "en", "es", style="other")


def _snapshot():
    root = Path(os.environ.get("HF_HOME", "/nonexistent")) / "hub/models--nvidia--Riva-Translate-4B-Instruct-v2"
    snaps = sorted((root / "snapshots").glob("*")) if root.exists() else []
    return snaps[0] if snaps else None


@pytest.mark.parametrize("style", ["card", "legacy"])
@pytest.mark.parametrize(("src", "tgt", "variant"), [("en", "es", "es"), ("es", "en", "es"), ("en", "es", "us")])
def test_prompt_equals_the_model_chat_template(style, src, tgt, variant):
    jinja2 = pytest.importorskip("jinja2")
    snap = _snapshot()
    if snap is None:
        pytest.skip("Riva-Translate snapshot is not in the cache")
    if style == "card":
        source = (snap / "chat_template.jinja").read_text()
    else:
        source = json.loads((snap / "tokenizer_config.json").read_text())["chat_template"]
    env = jinja2.Environment()
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(ValueError(m))
    tag = rt.lang_tag(src, tgt, variant)
    text = "The Lord is my shepherd."
    msgs = [{"role": "system", "content": tag}, {"role": "user", "content": text}]
    rendered = env.from_string(source).render(messages=msgs, add_generation_prompt=True)
    assert rendered == rt.build_prompt(text, src, tgt, variant, style)


class FakeServer:
    """Stands in for `_post`: /tokenize returns BOS then one id per character, /completion echoes a translation."""

    def __init__(self, double_bos=False):
        self.calls, self.double_bos = [], double_bos

    def __call__(self, url, payload, timeout):
        self.calls.append((url, payload))
        if url.endswith("/tokenize"):
            assert payload["add_special"] is False and payload["parse_special"] is True
            return {"tokens": ([1, 1] if self.double_bos else [1]) + [ord(c) for c in payload["content"][3:]]}
        prompt = "".join(chr(i) for i in payload["prompt"][1:])
        tgt = "es" if "Spanish" in prompt else "en"
        return {"content": f" [{tgt}] {prompt.split(': ', 1)[-1][:6]}\n"}


def test_engine_sends_greedy_token_request(monkeypatch):
    fake = FakeServer()
    monkeypatch.setattr(rt, "_post", fake)
    eng = rt.RivaLlamaCppEngine("http://x:1/").load()
    res = eng.translate("Hello there", source_lang="en", target_lang="es")
    assert res.text == "[es] Hello" and res.latency_ms >= 0
    url, body = fake.calls[-1]
    assert url == "http://x:1/completion"
    assert body["temperature"] == 0 and body["top_k"] == 1 and body["cache_prompt"] is False
    assert isinstance(body["prompt"], list) and body["prompt"][0] == 1


def test_engine_rejects_double_bos(monkeypatch):
    monkeypatch.setattr(rt, "_post", FakeServer(double_bos=True))
    with pytest.raises(RuntimeError, match="BOS"):
        rt.RivaLlamaCppEngine().load()


def _write(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_generate_output_format_resume_and_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(rt, "_post", FakeServer())
    sets = tmp_path / "set.jsonl"
    _write(
        sets,
        [
            {"id": "a", "stratum": "x", "src": "Hello there", "refs": ["Hola"], "lang_pair": "en-es", "group": "g"},
            {"id": "b", "stratum": "x", "src": "Dios es amor", "refs": ["God"], "lang_pair": "es-en", "group": "g"},
        ],
    )
    eng = rt.RivaLlamaCppEngine().load()
    out = tmp_path / "arm" / "set.jsonl"
    stats = rt.generate(eng, rt.read_items(sets), out, warmup=False)
    assert stats["n"] == 2 and stats["errors"] == 0 and stats["empty"] == 0
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert [r["id"] for r in rows] == ["a", "b"] and all(r["latency_ms"] >= 0 for r in rows)
    assert rows[1]["hyp"].startswith("[en]")
    # the output file loads with the Eval v2 schema loader
    assert list(schema.load_outputs(out)) == ["a", "b"]
    # a rerun adds nothing
    rt.generate(eng, rt.read_items(sets), out, warmup=False)
    assert len(out.read_text().splitlines()) == 2

    class Boom:
        def translate(self, *a, **k):
            raise RuntimeError("down")

    out2 = tmp_path / "boom.jsonl"
    st = rt.generate(Boom(), rt.read_items(sets), out2, warmup=False)
    assert st["errors"] == 2 and st["empty"] == 2
    assert json.loads(out2.read_text().splitlines()[0])["error"] == "down"


def test_read_items_drops_test_split_and_filters_smoke(tmp_path):
    _write(
        tmp_path / "terms.jsonl",
        [
            {"id": "t1", "src": "s1", "dir": "en-es", "split": "dev", "smoke": True},
            {"id": "t2", "src": "s2", "dir": "en-es", "split": "test", "smoke": True},
            {"id": "t3", "src": "s3", "dir": "es-en", "split": "dev", "smoke": False},
        ],
    )
    assert [i["id"] for i in rt.read_items(tmp_path / "terms.jsonl", only_smoke=True)] == ["t1"]
    assert [i["id"] for i in rt.read_items(tmp_path / "terms.jsonl")] == ["t1", "t3"]
    _write(tmp_path / "bad.jsonl", [{"id": "z", "src": "s", "dir": "fr-en"}])
    with pytest.raises(ValueError):
        rt.read_items(tmp_path / "bad.jsonl")


def test_vram_sampler_reports_peak_above_baseline():
    values = iter([1000, 1000, 5096, 3000])
    s = rt.VramSampler(interval=0.001, probe=lambda: next(values, 3000))
    with s:
        import time

        time.sleep(0.05)
    assert s.peak_gb == 4.0


def test_percentile():
    assert rt.percentile([1, 2, 3, 4], 50) == 2.5 and rt.percentile([], 50) is None


def test_lock_entry_is_pinned_and_screen_only():
    e = json.loads(LOCK.read_text())["models"]["riva-translate-4b-instruct-v2"]
    assert e["repo_id"] == "nvidia/Riva-Translate-4B-Instruct-v2" and len(e["revision"]) == 40
    assert e["revision"].startswith("040d958b")
    assert e["screen_only"] is True and e["required_for"] == []


def test_riva_screen_scores_the_smoke_term_subset_it_generates():
    from pathlib import Path

    text = (Path(__file__).resolve().parent.parent / "scripts" / "cuda" / "run_riva_translate_screen.sh").read_text()
    assert "--smoke-terms" in text
    start = text.index("extra=(--terms-system")
    block = text[start : text.index(")", start)]
    assert "--term-subset smoke" in block

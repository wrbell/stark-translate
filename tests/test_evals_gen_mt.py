"""Tests for evals/gen_mt.py. The engine is a fake: no server and no model."""

import json
from types import SimpleNamespace

import pytest

from evals import gen_mt, schema


class FakeEngine:
    def __init__(self, fail_on=()):
        self.calls = []
        self.fail_on = fail_on

    def translate(self, text, *, source_lang="en", target_lang="es"):
        self.calls.append((text, source_lang, target_lang))
        if text in self.fail_on:
            raise RuntimeError("boom")
        return SimpleNamespace(text=f"[{target_lang}] {text}", latency_ms=1.0)


def _write(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _items():
    return [
        {"id": "a", "stratum": "x", "src": "Hello", "refs": ["Hola"], "lang_pair": "en-es", "group": "g1"},
        {
            "id": "b",
            "stratum": "x",
            "src": "Dios es amor",
            "refs": ["God is love"],
            "lang_pair": "es-en",
            "group": "g1",
        },
    ]


def test_read_items_set_and_terms(tmp_path):
    _write(tmp_path / "set.jsonl", _items())
    items = gen_mt.read_items(tmp_path / "set.jsonl")
    assert [i["lang_pair"] for i in items] == ["en-es", "es-en"]
    terms = [
        {"id": "t1", "src": "s1", "dir": "en-es", "split": "dev", "smoke": True},
        {"id": "t2", "src": "s2", "dir": "en-es", "split": "test", "smoke": True},
        {"id": "t3", "src": "s3", "dir": "es-en", "split": None, "smoke": False},
    ]
    _write(tmp_path / "terms.jsonl", terms)
    assert [i["id"] for i in gen_mt.read_items(tmp_path / "terms.jsonl")] == ["t1", "t3"]  # test split dropped
    assert [i["id"] for i in gen_mt.read_items(tmp_path / "terms.jsonl", only_smoke=True)] == ["t1"]
    assert [i["id"] for i in gen_mt.read_items(tmp_path / "terms.jsonl", lang_pair="es-en")] == ["t3"]


def test_read_items_rejects_bad_pair(tmp_path):
    _write(tmp_path / "bad.jsonl", [{"id": "x", "src": "s", "dir": "fr-en"}])
    with pytest.raises(ValueError):
        gen_mt.read_items(tmp_path / "bad.jsonl")


def test_generate_writes_schema_output_and_directions(tmp_path):
    eng = FakeEngine()
    ticks = iter(x * 0.01 for x in range(100))
    out = tmp_path / "o.jsonl"
    st = gen_mt.generate(eng, _as_items(_items()), out, warmup=False, now=lambda: next(ticks))
    assert eng.calls == [("Hello", "en", "es"), ("Dios es amor", "es", "en")]
    hyps = schema.load_outputs(out)  # the output is valid for evals.run
    assert hyps == {"a": "[es] Hello", "b": "[en] Dios es amor"}
    assert st["n"] == 2 and st["errors"] == 0 and st["latency_ms_p50"] == pytest.approx(10.0)


def _as_items(rows):
    return [{"id": r["id"], "src": r["src"], "lang_pair": r["lang_pair"]} for r in rows]


def test_generate_resumes_and_records_errors(tmp_path):
    out = tmp_path / "o.jsonl"
    items = _as_items(_items())
    eng = FakeEngine(fail_on=("Dios es amor",))
    st = gen_mt.generate(eng, items, out, warmup=False)
    assert st["errors"] == 1 and st["empty"] == 1
    eng2 = FakeEngine()
    st2 = gen_mt.generate(eng2, items, out, warmup=False)
    assert eng2.calls == []  # both ids already in the file
    assert st2["n"] == 2
    assert len(out.read_text().splitlines()) == 2


def test_warmup_is_not_written(tmp_path):
    eng = FakeEngine()
    gen_mt.generate(eng, _as_items(_items())[:1], tmp_path / "o.jsonl", warmup=True)
    assert len(eng.calls) == len(gen_mt.WARMUP) + 1
    assert len((tmp_path / "o.jsonl").read_text().splitlines()) == 1


def test_percentile_and_sha_cache(tmp_path):
    assert gen_mt.percentile([1, 2, 3, 4], 50) == 2.5
    assert gen_mt.percentile([], 50) is None
    f = tmp_path / "m.gguf"
    f.write_bytes(b"abc")
    cache = tmp_path / "c.json"
    h = gen_mt.sha256_file(f, cache)
    assert h == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert json.loads(cache.read_text())  # cached
    assert gen_mt.sha256_file(f, cache) == h


def test_vram_sampler_reports_peak_above_baseline():
    vals = iter([1000, 1000, 5120, 3000, 3000, 3000, 3000, 3000])
    with gen_mt.VramSampler(interval=0.001, probe=lambda: next(vals, 3000)) as s:
        import time

        time.sleep(0.05)
    assert s.peak_gb == pytest.approx((5120 - 1000) / 1024, abs=1e-3)


def test_merge_meta_keeps_the_first_run_and_gives_each_set_its_peak():
    first = gen_mt.merge_meta({}, {"model": "m", "vram_peak_gb": 5.1, "sets": {"sermon_en_es": {"n": 2}}})
    assert first == {"model": "m", "vram_peak_gb": 5.1, "sets": {"sermon_en_es": {"n": 2, "vram_peak_gb": 5.1}}}
    both = gen_mt.merge_meta(first, {"model": "m", "vram_peak_gb": 3.0, "sets": {"scripture": {"n": 1}}})
    assert both["vram_peak_gb"] == 5.1  # a later set does not replace the earlier run's top-level numbers
    assert both["sets"]["sermon_en_es"]["vram_peak_gb"] == 5.1 and both["sets"]["scripture"]["vram_peak_gb"] == 3.0


def _mixed_terms(tmp_path):
    p = tmp_path / "terms_v1.1.jsonl"
    rows = [
        {"id": "a", "src": "x", "src_asr": "y", "lang_pair": "en-es", "split": "dev"},
        {"id": "b", "src": "x", "src_asr": "y", "lang_pair": "en-es", "split": "test"},
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return p


@pytest.mark.parametrize("mod", ["evals.gen_mt", "evals.mt_candidates.riva_translate"])
def test_generators_accept_a_mixed_split_file_and_refuse_a_test_name(tmp_path, mod, monkeypatch):
    import importlib

    m = importlib.import_module(mod)
    monkeypatch.setattr(m, "start_server", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("reached")))
    monkeypatch.setattr(m, "server_build", lambda b: "b")
    monkeypatch.setattr(m, "sha256_file", lambda *a, **k: "0")
    mixed = _mixed_terms(tmp_path)
    args = ["--serve", "--server-bin", "b", "--model", "m", "--out", str(tmp_path / "o.jsonl")]
    with pytest.raises(RuntimeError, match="reached"):  # past the guard
        m.main(["--set", str(mixed), *args])
    named = tmp_path / "x_test.jsonl"
    named.write_text("{}\n")
    with pytest.raises(SystemExit, match="refused"):
        m.main(["--set", str(named), *args])


def test_read_items_src_field_and_missing_field(tmp_path):
    from evals.gen_mt import read_items, src_field_for

    p = _mixed_terms(tmp_path)
    assert read_items(p, src_field="src_asr")[0]["src"] == "y"
    with pytest.raises(ValueError, match="'nope'"):
        read_items(p, src_field="nope")
    assert src_field_for(["src_asr"], "a") == "src_asr"
    assert src_field_for([f"{p}=src_asr"], p) == "src_asr" and src_field_for([f"{p}=src_asr"], "other") == "src"


def test_server_flags_turn_off_the_host_prompt_cache(monkeypatch):
    # GPU job 128 (2026-12-20): host prompt-cache saves stalled requests 1-2.4 s; --cache-ram 0 removed every stall
    # with 200/200 identical outputs. Both pinned servers (b9022, v1.2.0) accept the flag.
    seen = {}
    monkeypatch.setattr(gen_mt.subprocess, "Popen", lambda cmd, **k: seen.setdefault("cmd", cmd))
    gen_mt.start_server("llama-server", "m.gguf")
    cmd = seen["cmd"]
    assert cmd[cmd.index("--cache-ram") + 1] == "0"

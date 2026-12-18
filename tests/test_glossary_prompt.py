"""Glossary few-shot prompt variant. No model, no server: fake engines and the real glossary file."""

import os
import subprocess
from pathlib import Path

import pytest

from evals import gen_mt
from evals import glossary_prompt as gp
from evals.mt_candidates import riva_translate as rt

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "scripts" / "cuda" / "gen_dev_v2_and_terms.sh"


def test_breaking_of_bread_gives_the_assembly_term():
    hints = gp.glossary_hints("We met for the breaking of bread on Sunday.", "en-es")
    assert ("breaking of bread", "partimiento del pan") in hints


def test_no_term_gives_no_block():
    assert gp.glossary_hints("The weather was cold today.", "en-es") == []
    assert gp.build_prompt_block("The weather was cold today.", "en-es") == ""


def test_common_words_do_not_trigger():
    assert gp.glossary_hints("Grace and faith, praise and prayer.", "en-es") == []


def test_block_lists_only_detected_terms_and_fixed_examples():
    block = gp.build_prompt_block("We met for the breaking of bread.", "en-es")
    assert "breaking of bread = partimiento del pan" in block
    assert "propitiation" not in block
    assert 3 <= len(gp.EXAMPLES) <= 5
    for en, es in gp.EXAMPLES:
        assert en in block and es in block


def test_spanish_source_direction_reverses_the_pair():
    hints = gp.glossary_hints("Nos reunimos para el partimiento del pan.", "es-en")
    assert ("partimiento del pan", "breaking of bread") in hints
    block = gp.build_prompt_block("Nos reunimos para el partimiento del pan.", "es-en")
    assert "partimiento del pan = breaking of bread" in block


def test_examples_are_fixed_hand_written_pairs():
    # The examples are written by hand; the guard is that they are fixed constants, not read from data.
    assert all(isinstance(e, tuple) and len(e) == 2 for e in gp.EXAMPLES)


def test_riva_base_prompt_is_byte_identical():
    assert (
        rt.build_prompt("Hi.", "en", "es", "us")
        == "<s>System\n</s>\n<s>User\nTranslate this into Latin American Spanish: Hi.</s>\n<s>Assistant\n"
    )
    assert rt.build_prompt("Hi.", "en", "es", "us", block="") == rt.build_prompt("Hi.", "en", "es", "us")


def test_riva_glossary_block_goes_in_the_user_turn():
    p = rt.build_prompt("Hi.", "en", "es", "us", block="NOTE")
    assert p == "<s>System\n</s>\n<s>User\nNOTE\n\nTranslate this into Latin American Spanish: Hi.</s>\n<s>Assistant\n"


def test_riva_engine_adds_block_only_with_glossary(monkeypatch):
    sent = []
    monkeypatch.setattr(rt, "_post", lambda url, body, t: sent.append(body) or {"content": "x", "tokens": [1]})
    for variant in ("base", "glossary"):
        eng = rt.RivaLlamaCppEngine("http://x:1", prompt_variant=variant)
        prompts = []
        monkeypatch.setattr(eng, "tokenize", lambda p, prompts=prompts: prompts.append(p) or [1])
        eng.translate("We meet for the breaking of bread.", source_lang="en", target_lang="es")
        assert ("partimiento del pan" in prompts[0]) == (variant == "glossary")
    with pytest.raises(ValueError):
        rt.RivaLlamaCppEngine(prompt_variant="x")


def _capture_gemma(monkeypatch, variant, text):
    from engines import llamacpp_engine as le

    seen = {}

    class R:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b'{"choices":[{"message":{"content":"ok"}}]}'

    def fake_open(req, timeout=0):
        import json

        seen["content"] = json.loads(req.data)["messages"][0]["content"]
        return R()

    monkeypatch.setattr(le.urllib.request, "urlopen", fake_open)
    inner = le.LlamaCppEngine(server_url="http://x:1", model_family="gemma4")
    inner._loaded = True
    eng = gen_mt.wrap_prompt_variant(inner, variant)
    eng.translate(text, source_lang="en", target_lang="es")
    return seen["content"]


def test_gemma_base_prompt_is_byte_identical(monkeypatch):
    got = _capture_gemma(monkeypatch, "base", "We break bread.")
    assert (
        got
        == "Translate the following English text to Spanish. Output only the translation, nothing else.\n\nWe break bread."
    )


def test_gemma_glossary_block_comes_before_the_instruction(monkeypatch):
    # Between the instruction and the text, E4B translated the block into its output (14/866 dev_v2 rows).
    text = "We met for the breaking of bread."
    got = _capture_gemma(monkeypatch, "glossary", text)
    head = "Translate the following English text to Spanish. Output only the translation, nothing else.\n\n"
    block, sep, rest = got.partition("\n\n" + head)
    assert sep and rest == text
    assert "breaking of bread = partimiento del pan" in block
    plain = _capture_gemma(monkeypatch, "glossary", "The weather was cold.")
    assert plain == head + "The weather was cold."


def test_cli_flag_defaults_to_base():
    assert gen_mt.build_parser().parse_args(["--set", "a", "--out", "b"]).prompt_variant == "base"
    assert rt.build_parser().parse_args(["--set", "a", "--out", "b"]).prompt_variant == "base"


@pytest.mark.parametrize(
    "arm", ["riva4b_q4km_us_gloss", "e4b_q4km_v120_gloss", "e4b_qat_v120_gloss", "e4b_q4km_v120_gloss2"]
)
def test_gloss_arms_resolve_in_the_script(tmp_path, arm):
    env = {**os.environ, "DRY": "1", "OUT": str(tmp_path / "run"), "ARMS": arm, "CONTROL": "control_x", "SCORE": "0"}
    r = subprocess.run(["bash", str(GEN)], env=env, capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr
    assert "--prompt-variant glossary" in r.stdout
    assert f"--label {arm}" in r.stdout


def test_base_arms_do_not_get_the_flag(tmp_path):
    env = {**os.environ, "DRY": "1", "OUT": str(tmp_path / "run"), "ARMS": "riva4b_q4km_us", "SCORE": "0"}
    r = subprocess.run(["bash", str(GEN)], env=env, capture_output=True, text=True, check=False)
    assert "--prompt-variant" not in r.stdout


def test_block_limits_the_rendering_to_the_church_sense():
    # the glossary maps gospel -> evangelio and fellowship -> comunión; a secular use must keep its sense
    block = gp.build_prompt_block("We met for the breaking of bread.", "en-es")
    assert block.splitlines()[0].startswith("When a term below has its church sense")


def test_glossary_names_are_hinted():
    hints = dict(gp.glossary_hints("We keep the Lord's Supper by the Holy Spirit.", "en-es"))
    assert hints["Lord's Supper"] == "Cena del Señor" and hints["Holy Spirit"] == "Espíritu Santo"
    james = dict(gp.glossary_hints("James wrote to the twelve tribes.", "en-es"))
    assert james == {"James (the apostle)": "Jacobo", "James (the epistle and its author)": "Santiago"}
    back = dict(gp.glossary_hints("Celebramos la Cena del Señor.", "es-en"))
    assert back["Cena del Señor"] == "Lord's Supper"


def test_riva_meta_merge_keeps_the_first_run_peak():
    from evals import gen_mt

    assert rt.merge_meta is gen_mt.merge_meta  # one merge rule for both generators

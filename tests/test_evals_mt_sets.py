"""Tests for evals.build_mt_sets and the MT split in evals.decontam. Tiny fixtures; evals.llm is mocked."""

from __future__ import annotations

import json

import pytest

from evals import build_mt_sets as b
from evals import decontam as dc
from evals import splits as sp

GLOSS = {
    "atonement": "expiación",
    "grace": "gracia",
    "born again": "nacido de nuevo",
    "Moses": "Moisés",
    "James": "Santiago",
    "James (apostle)": "Jacobo",
}
VERSE = "In the beginning was the Word and the Word was with God and the Word was God"


def tagger():
    return b.Tagger(GLOSS, [VERSE], ["Jerusalem"])


def test_segment_merges_fragments_and_keeps_bounds():
    text = (
        "Amen. Yes. We are here today to read the word of God together with all of you. Thank you so much for coming."
    )
    segs = b.segment_text(text)
    assert segs[0].startswith("Amen. Yes. We are here")
    assert all(8 <= len(s.split()) <= 60 for s in segs)
    assert " ".join(segs).count("Thank you so much") == 1


def test_segment_abbreviation_and_long_split():
    assert len(b.split_sentences("Mr. Smith went to Jerusalem today. Then he came home.")) == 2
    long = ", ".join(["and the Lord said unto the people of the land"] * 12) + "."
    segs = b.segment_text(long)
    assert len(segs) >= 2 and all(len(s.split()) <= 60 for s in segs)


def test_tags():
    t = tagger()
    assert "scripture_quote" in t.tags(
        "In the beginning was the Word, and the Word was with God, and the Word was God."
    )
    assert "name" in t.tags("Then Moses went up to Jerusalem to speak with them all day long.")
    assert "term" in t.tags("We are saved by grace through the atonement of Christ on the cross today.")
    assert t.tags("We should be glad that we gather here today to sing and to pray together now.") == ["plain"]
    assert "grace" in " ".join(t.term_hits("By grace and atonement"))
    long = " ".join(["word"] * 45)
    assert "long" in t.tags(long)


def test_glossary_james_has_both_senses():
    g = tagger().glossary_for("James said that Moses saw the atonement.")
    assert g["James (the apostle)"] == "Jacobo"
    assert g["James (the epistle and its author)"] == "Santiago"
    assert g["Moses"] == "Moisés" and g["atonement"] == "expiación"


def _cands(n_sermons=5, per=40):
    t = tagger()
    out = []
    for s in range(n_sermons):
        for i in range(per):
            kind = i % 5
            text = [
                "In the beginning was the Word and the Word was with God and the Word was God",
                "Then Moses went up to Jerusalem to speak with the people there today",
                "We are saved by the atonement of Christ and we are born again by faith",
                " ".join(["many"] * 45),
                "We gather here today to sing and to pray together with all our friends",
            ][kind] + f" number{s}x{i}"
            out.append(
                {"id": f"s{s}-{i:04d}", "sermon": f"s{s}", "src": text, "prev": "", "tags": t.tags(text),
                 "n_names": len(t.name_hits(text)), "n_terms": len(t.term_hits(text))}
            )  # fmt: skip
    return out


def test_sample_strata_quota_and_cap():
    picked, rep = b.sample_strata(_cands(), 70, cap=20, seed=1)
    assert len(picked) == 70
    assert {p["stratum"] for p in picked} == set(b.STRATA_ORDER)
    assert rep["got"]["scripture_quote"] == rep["target"]["scripture_quote"] == 10
    per = {}
    for p in picked:
        per[p["sermon"]] = per.get(p["sermon"], 0) + 1
    assert max(per.values()) <= 20
    again, _ = b.sample_strata(_cands(), 70, cap=20, seed=1)
    assert [p["id"] for p in again] == [p["id"] for p in picked]  # deterministic
    other, _ = b.sample_strata(_cands(), 30, cap=20, seed=2, exclude={p["id"] for p in picked})
    assert not {p["id"] for p in other} & {p["id"] for p in picked}


def test_quotas_sum():
    assert sum(b.quotas(700).values()) == 700 and b.quotas(700)["scripture_quote"] == 100


def _transcripts():
    base = "the lord is my shepherd and I shall not want he makes me lie down in green pastures sentence"
    return {
        "AAAAAAAAAA1": f"{base} alpha one. " * 3,
        "BBBBBBBBBB2": "We went to the market and bought many apples and pears for the harvest festival today. " * 3,
        "CCCCCCCCCC3": "Completely different words about boats and the sea and the fishermen who worked there all night long. "
        * 3,
    }


def test_clean_sermon_check_by_id_and_text():
    tr = _transcripts()
    near = tr["BBBBBBBBBB2"].split(". ")[0]
    rows = [
        {"en": "x y", "chunk_source": "Title_(1_1_26)_AAAAAAAAAA1"},  # names sermon A by id
        *[{"en": near + f" tail{i}"} for i in range(0)],
        {"en": near},
    ]
    clean, bad = b.clean_sermon_check(tr, [("c1", "mt_sermon", rows)], text_hit_exclude=1)
    assert "AAAAAAAAAA1" in bad and bad["AAAAAAAAAA1"]["id_rows"] == 1
    assert "BBBBBBBBBB2" in bad and bad["BBBBBBBBBB2"]["text_hits"] >= 1
    assert clean == {"CCCCCCCCCC3"}
    clean2, _ = b.clean_sermon_check(tr, [("w", "whisper", rows)], text_hit_exclude=1)
    assert clean2 == set(tr)  # whisper corpora are ignored


def test_select_sermons_must_and_types():
    pool = [
        {"id": f"{t[0]}{i:010d}"[:11], "type": t, "date": f"202{i % 3}-01-01", "speakers": None}
        for t in ("gospel", "ministry", "conference")
        for i in range(6)
    ]
    must = [pool[0]["id"]]
    chosen = b.select_sermons(pool, must, 6)
    ids = [s["id"] for s in chosen]
    assert ids[0] == must[0] and len(ids) == len(set(ids)) == 6
    assert {s["type"] for s in chosen} == {"gospel", "ministry", "conference"}


def test_build_mt_registry_disjoint(monkeypatch):
    tr = {f"V{i:010d}": "word " * 1600 for i in range(8)}
    reg = sp.SermonRegistry(
        data={},
        by_id={
            f"V{i:010d}": {"id": f"V{i:010d}", "split": "dev" if i < 2 else "train", "type": "gospel"} for i in range(8)
        },
    )
    out = b.build_mt_registry(reg, tr, set(tr), {}, test_target=4, dev_target=2)
    test, dev = {s["id"] for s in out["mt_test"]}, {s["id"] for s in out["mt_dev"]}
    assert len(test) == 4 and len(dev) == 2 and not test & dev and out["disjoint"]


def test_decontam_protects_mt_splits(tmp_path, monkeypatch):
    reg = {"mt_test": [{"id": "ZZZZZZZZZZ1"}], "mt_dev": [{"id": "YYYYYYYYYY2"}]}
    p = tmp_path / "mt_splits.json"
    p.write_text(json.dumps(reg))
    monkeypatch.setattr(dc, "MT_REGISTRY", p)
    assert dc.load_mt_ids()["mt_test"] == {"ZZZZZZZZZZ1"}
    row_test = {"en": "hello there", "chunk_source": "Title_ZZZZZZZZZZ1"}
    row_dev = {"en": "hello there", "chunk_source": "Title_(1_2_21)_YYYYYYYYYY2"}
    row_ok = {"en": "hello there", "chunk_source": "Title_XXXXXXXXXX3"}
    with pytest.raises(dc.EvalLeakError):
        dc.assert_no_eval_leak_rows([row_test], splits=("mt_test",), text=False)
    with pytest.raises(dc.EvalLeakError):
        dc.assert_no_eval_leak_rows([row_dev], splits=("mt_dev",), text=False)
    assert dc.assert_no_eval_leak_rows([row_ok], splits=("mt_test", "mt_dev"), text=False).leaks == 0
    # the old API is unchanged: a plain test check ignores an MT-only sermon
    assert dc.assert_no_eval_leak_rows([row_test], splits=("test",), text=False).leaks == 0


# --- reference pipeline with a mocked evals.llm ---------------------------------------------


def _segs(n):
    return [
        {"id": f"s-{i:04d}", "sermon": "s", "src": f"We read about Moses and the grace of God in verse {i} today", "prev": "",
         "tags": ["name"], "stratum": "name"}
        for i in range(n)
    ]  # fmt: skip


def fake_llm(monkeypatch, *, disagree=(), second_same=(), b_missing=()):
    calls = []

    def batch_json(model, items, build_prompt, schema, batch_size=25, max_workers=4, **kw):
        calls.append((model, len(items)))
        prompt = build_prompt(items)
        out = []
        for it in items:
            if "same" in json.dumps(schema):
                diff = it["id"] in disagree
                same = (it["id"] in second_same) if model == "neon" else not diff
                out.append({"id": it["id"], "same": same, "reason": "r"})
            elif "changed" in json.dumps(schema):
                out.append({"id": it["id"], "es": it["draft"] + " (ed)", "changed": True})
            else:
                es = "Leemos sobre Moisés y la gracia de Dios en el versículo hoy " + model
                out.append({"id": "bad" if (model == "codex" and it["id"] in b_missing) else it["id"], "es": es})
        assert "Jacobo" in prompt or "same=true" in prompt
        return out

    monkeypatch.setattr(b.llm, "batch_json", batch_json)
    return calls


def test_build_en_es_control_flow(monkeypatch):
    calls = fake_llm(monkeypatch, disagree={"s-0001", "s-0002"}, second_same={"s-0002"}, b_missing={"s-0003"})
    kept, st = b.build_en_es(_segs(5), tagger())
    ids = [k["id"] for k in kept]
    assert ids == ["s-0000", "s-0002", "s-0004"]  # 0001 dropped by both judges; 0003 missing ref B
    by = {k["id"]: k for k in kept}
    assert by["s-0002"]["adjudication"] == "split_kept" and by["s-0000"]["adjudication"] == "agree"
    assert len(by["s-0000"]["refs"]) == 2 and by["s-0000"]["refs"][0].endswith("(ed)")
    assert st.judge1_diff == 2 and st.judge2_same == 1 and [d["id"] for d in st.dropped] == ["s-0001"]
    assert [m["id"] for m in st.missing] == ["s-0003"]
    models = [m for m, _ in calls]
    assert models.count("neon") == 2 and "codex" in models  # edit pass, second verdict
    assert st.as_dict()["judge1_agree_rate"] == pytest.approx(2 / 4)


def test_build_es_en_flags_translationese(monkeypatch):
    fake_llm(monkeypatch)
    out = b.build_es_en(_segs(3), tagger())
    assert len(out) == 3 and all(o["translationese"] for o in out)
    assert out[0]["refs"] == [_segs(3)[0]["src"]] and out[0]["src"].startswith("Leemos")


def test_length_guard():
    assert not b._length_ok("one two three four five six seven eight", "uno")
    assert b._length_ok("one two three four five six seven eight", "uno dos tres cuatro cinco seis siete")


def test_to_row_matches_schema_and_register_sets(tmp_path):
    from evals import schema

    seg = {**_segs(1)[0], "refs": ["a", "b"], "adjudication": "agree"}
    row = b.to_row(seg, "en-es")
    s = schema.parse_segment(row)
    assert s.group == "s" and s.src_asr is None and len(s.refs) == 2
    f = tmp_path / "mt_sermon_en_es"
    f.mkdir()
    p = f / "test.jsonl"
    b.write_jsonl(p, [row])
    (tmp_path / "sets.json").write_text('{"terms": {"n": 5}}')
    reg = b.register_sets({"mt_sermon_en_es/test": p}, tmp_path / "sets.json")
    assert reg["terms"] == {"n": 5}
    e = reg["mt_sermon_en_es"]["test"]
    assert e["n"] == 1 and e["sha256"] == b.sha256_of(p)
    assert len(schema.load_dataset(p)) == 1


def test_spanish_overlap_detects_shift():
    a = "Y dijo Dios sea la luz y fue la luz sobre la tierra"
    assert b.spanish_overlap(a, a) == 1.0
    assert b.spanish_overlap(a, "Guardad pues mis mandamientos y ejecutadlos Yo Jehová") < 0.12


def test_gemma_trainer_guards_the_mt_splits(monkeypatch):
    """MT training must stop on the MT test and dev sermons, not only the STT test split."""
    import training.train_gemma4 as tg

    seen = {}

    def fake(rows, label="rows", *, splits=("test",), **kw):
        seen["splits"] = tuple(splits)
        return dc.LeakReport(rows=len(rows)) if hasattr(dc, "LeakReport") else None

    monkeypatch.delenv("STARK_SKIP_EVAL_LEAK_CHECK", raising=False)
    monkeypatch.setattr(dc, "assert_no_eval_leak_rows", fake)
    tg.check_eval_leak([{"en": "a", "es": "b"}])
    assert {"test", "mt_test", "mt_dev"} <= set(seen["splits"])

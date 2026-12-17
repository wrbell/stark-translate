"""Tests for evals.splits and evals.decontam. Tiny fixtures, no models."""

from __future__ import annotations

import itertools
import json

import pytest

from evals import decontam as dc
from evals import splits as sp


def _sermon(vid, date, typ="gospel", seen=(), sources=("deepgram",), speakers=None):
    return sp.Sermon(
        id=vid, title=vid, date=date, type=typ, seen_in=list(seen), sources=list(sources), speakers=speakers
    )


def _universe():
    ids = {}
    for i in range(12):
        vid = f"g{i:010d}"[-11:]
        ids[vid] = _sermon(vid, f"2025-01-{i + 1:02d}", "gospel")
    for i in range(8):
        vid = f"m{i:010d}"[-11:]
        ids[vid] = _sermon(vid, f"2025-02-{i + 1:02d}", "ministry")
    ids["FRESHAAAAA1"] = _sermon("FRESHAAAAA1", "2026-03-22")
    ids["LATESEEN__1"] = _sermon("LATESEEN__1", "2026-03-15")
    return ids


def test_video_id_from_name():
    assert sp.video_id_from_name("Gospel Message (3\u29f822\u29f826)_4Es8SrciqV0_00012.wav") == "4Es8SrciqV0"
    assert sp.video_id_from_name("Gospel_Message_(2_8_26)_BpIELcuh8O0") == "Gospel_Message_(2_8_26)_BpIELcuh8O0"[-11:]
    assert sp.video_id_from_name("x_4-8ngvHBjsA.deepgram.json") == "4-8ngvHBjsA"
    assert sp.video_id_from_name("deepl") is None
    assert sp.video_id_from_name("12b") is None


def test_parse_date():
    assert sp.parse_date("Gospel Message (3/22/26)") == "2026-03-22"
    assert sp.parse_date("Gospel_Message_(2_8_26)_x") == "2026-02-08"
    assert sp.parse_date("no date here") is None


def test_assignment_is_exclusive_deterministic_and_disjoint():
    exposure = {"LATESEEN__1": ["whisper_sttdata_198k"]}
    a = sp.assign_splits(_universe(), exposure, dev_target=5, seed=1, fresh_ids=["FRESHAAAAA1"])
    b = sp.assign_splits(_universe(), exposure, dev_target=5, seed=1, fresh_ids=["FRESHAAAAA1"])
    assert {k: s.split for k, s in a.items()} == {k: s.split for k, s in b.items()}
    assert all(s.split in sp.SPLITS for s in a.values())
    assert a["FRESHAAAAA1"].split == "test"
    # a post-cutoff sermon that training saw cannot be a test sermon
    assert a["LATESEEN__1"].split == "train"
    assert "post_cutoff_seen_in_training" in a["LATESEEN__1"].flags
    dev = [s for s in a.values() if s.split == "dev"]
    assert len(dev) == 5
    assert {s.type for s in dev} == {"gospel", "ministry"}  # stratified by type


def test_dev_excludes_mt_corpora_and_untranscribed():
    u = _universe()
    exposure = {vid: ["mt_deepl_sermon_pairs_10000"] for vid in list(u)[:12]}
    u["m0000000007"].sources = []  # no transcript
    sp.assign_splits(u, exposure, dev_target=6, seed=3, fresh_ids=[])
    for s in u.values():
        if s.split == "dev":
            assert not any(c.startswith("mt_") for c in s.seen_in)
            assert s.sources


def test_different_seed_changes_dev_pick():
    a = sp.assign_splits(_universe(), {}, dev_target=4, seed=1, fresh_ids=[])
    first = {k for k, s in a.items() if s.split == "dev"}
    b = sp.assign_splits(_universe(), {}, dev_target=4, seed=2, fresh_ids=[])
    assert first != {k for k, s in b.items() if s.split == "dev"}


def _registry():
    data = {
        "counts": {},
        "sermons": [
            {"id": "TESTAAAAAA1", "split": "test"},
            {"id": "DEVAAAAAAA1", "split": "dev"},
            {"id": "TRAINAAAAA1", "split": "train"},
        ],
    }
    return sp.SermonRegistry(data=data, by_id={s["id"]: s for s in data["sermons"]})


EVAL_TEXT = "and so we come to the cross where he paid the full price for our sin today"


def _index():
    return dc.EvalIndex([dc.EvalSegment(EVAL_TEXT, "test", "TESTAAAAAA1"), dc.EvalSegment("a b c", "test")])


def test_leak_by_sermon_id():
    rows = [
        {"file_name": "T_TESTAAAAAA1_00001.wav", "transcription": "x"},
        {"file_name": "T_DEVAAAAAAA1_00001.wav", "transcription": "x"},
        {"file_name": "T_TRAINAAAAA1_00001.wav", "transcription": "x"},
        {"en": "e", "es": "s", "chunk_source": "Gospel_Message_(1_1_26)_TESTAAAAAA1"},
    ]
    rep = dc.scan_rows(rows, _registry(), None)
    assert (rep.id_test, rep.id_dev, rep.rows) == (2, 1, 4)
    only_test = dc.scan_rows(rows, _registry(), None, splits=("test",))
    assert (only_test.id_test, only_test.id_dev) == (2, 0)


def test_leak_by_exact_and_near_text():
    rows = [
        {"en": EVAL_TEXT.upper() + "!"},  # exact after normalization
        {"en": EVAL_TEXT + " amen"},  # near: 14 of 15 grams shared
        {"en": "something else entirely about a different topic in a different sermon"},
        {"en": "a b c"},  # too short to count
    ]
    rep = dc.scan_rows(rows, _registry(), _index())
    assert rep.exact["test"] == 1
    assert rep.near["test"] == 1
    assert rep.text_hits == 2
    assert rep.leaks == 0  # two quoted lines are inside the tolerance
    many = dc.scan_rows([{"en": EVAL_TEXT}] * 3, _registry(), _index())
    assert many.leaks == 3


def test_prompt_rows_are_checked():
    prompt = (
        "Translate the following English text to Spanish. Output only the translation, nothing else.\n\n" + EVAL_TEXT
    )
    rep = dc.scan_rows([{"prompt": prompt, "chosen": "x"}], _registry(), _index())
    assert rep.exact["test"] == 1


def test_assert_no_eval_leak_raises_and_passes(tmp_path, monkeypatch):
    monkeypatch.setattr(dc, "_context", lambda splits, text, verses: (_registry(), _index(), None))
    bad = tmp_path / "bad.jsonl"
    bad.write_text((json.dumps({"en": EVAL_TEXT}) + "\n") * 3, encoding="utf-8")
    good = tmp_path / "good.jsonl"
    good.write_text(json.dumps({"en": "nothing in common with eval text at all here today"}) + "\n", encoding="utf-8")
    with pytest.raises(dc.EvalLeakError):
        dc.assert_no_eval_leak([good, bad])
    assert dc.assert_no_eval_leak([good])[str(good)].leaks == 0
    with pytest.raises(dc.EvalLeakError):
        dc.assert_no_eval_leak_rows([{"file_name": "T_TESTAAAAAA1_00001.wav"}])


def test_drop_eval_sermons(monkeypatch):
    monkeypatch.setattr(sp, "load_sermon_registry", _registry)
    kept = dc.drop_eval_sermons(["/a/T_TESTAAAAAA1.wav", "/a/T_DEVAAAAAAA1.wav", "/a/T_TRAINAAAAA1.wav"])
    assert kept == ["/a/T_TRAINAAAAA1.wav"]


def test_committed_sermon_registry_is_consistent():
    reg = sp.load_sermon_registry()
    ids = [s["id"] for s in reg.data["sermons"]]
    assert len(ids) == len(set(ids))
    assert reg.ids("test").isdisjoint(reg.ids("dev"))
    assert set(sp.FRESH_EVAL_IDS) <= reg.ids("test")
    assert 10 <= len(reg.ids("dev")) <= 40  # 14 old + 12 fresh_2026h2
    assert reg.data["counts"]["test"] == len(reg.ids("test"))
    assert all(s["split"] in sp.SPLITS for s in reg.data["sermons"])
    assert all("sha256" in v for v in reg.data["source_files"].values())


def _table():
    # book A: chapters 1-3 (verses 1-10), book B: chapters 1-2 (verses 11-16)
    return {
        "test_ranges": [[4, 6]],
        "dev_ranges": [[14, 16]],
        "chapter_table": [["A", 1, 1, 3], ["A", 2, 4, 6], ["A", 3, 7, 10], ["B", 1, 11, 13], ["B", 2, 14, 16]],
    }


def test_verse_split_lookup():
    d = _table()
    vs = sp.VerseSplit(
        d,
        {k: [r[0] for r in d[f"{k}_ranges"]] for k in ("test", "dev")},
        {k: [r[1] for r in d[f"{k}_ranges"]] for k in ("test", "dev")},
    )
    assert [vs.split_of(v) for v in (3, 4, 6, 7, 13, 14, 16)] == [None, "test", "test", None, None, "dev", "dev"]
    assert vs.chapter_of(8) == ("A", 3)
    assert vs.chapter_of(11) == ("B", 1)


def test_pick_heldout_chapters_disjoint_and_not_adjacent():
    chapters = [
        {"book_id": 1, "book": "A", "chapter": c, "start": (c - 1) * 100 + 1, "end": c * 100} for c in range(1, 41)
    ]
    pick = sp.pick_heldout_chapters(chapters, test_verses=800, dev_verses=400, seed=5)
    t = {(c["book_id"], c["chapter"]) for c in pick["test"]}
    d = {(c["book_id"], c["chapter"]) for c in pick["dev"]}
    assert t and d and t.isdisjoint(d)
    chosen = sorted(c for _, c in t | d)
    assert all(b - a > 1 for a, b in itertools.pairwise(chosen))
    again = sp.pick_heldout_chapters(chapters, test_verses=800, dev_verses=400, seed=5)
    assert pick == again


def test_committed_verse_registry_is_consistent():
    vs = sp.load_verse_split()
    test = {tuple(c) for c in vs.data["test_chapters"]}
    dev = {tuple(c) for c in vs.data["dev_chapters"]}
    assert test and dev and test.isdisjoint(dev)
    assert vs.split_of(1) in (None, "test", "dev")
    assert vs.data["chapter_table"][-1][3] == 31102


def test_fresh_eval_resolver_skips_empty_split(tmp_path, monkeypatch):
    base = tmp_path / "stark_data" / "eval_fresh_dataset"
    (base / "eval").mkdir(parents=True)
    (base / "train").mkdir()
    (base / "eval" / "metadata.jsonl").write_text("")
    row = {"file_name": "Gospel Message (3\u29f822\u29f826)_4Es8SrciqV0_00000.wav", "transcription": "hello there"}
    (base / "train" / "metadata.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    monkeypatch.setattr(sp, "data_roots", lambda: [tmp_path])
    assert sp.fresh_eval_metadata_path() == base / "train" / "metadata.jsonl"
    rows = sp.fresh_eval_rows()
    assert rows[0]["sermon_id"] == "4Es8SrciqV0"
    monkeypatch.setattr(sp, "data_roots", lambda: [tmp_path / "nowhere"])
    assert sp.fresh_eval_rows() == []

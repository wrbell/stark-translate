"""Tests for evals.build_stt_sets. The LLM calls are mocked. No model loads, no network."""

import json
import re
from pathlib import Path

import numpy as np
import pytest

from evals import build_stt_sets as bs
from evals import llm, splits


@pytest.fixture(autouse=True)
def simple_normalizer(monkeypatch):
    """The real normalizer needs whisper_normalizer; tests use a simple one."""
    monkeypatch.setattr(bs, "get_normalizer", lambda lang="en": lambda s: re.sub(r"[^\w\s]", "", s.lower()))


def tone(seconds, amp=8000, sr=16000):
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.int16)


def quiet(seconds, sr=16000):
    return np.zeros(int(seconds * sr), dtype=np.int16)


# --- audio and chunking ------------------------------------------------------


def test_wav_roundtrip(tmp_path):
    x = tone(0.5)
    bs.write_wav(tmp_path / "a" / "x.wav", x)
    y, sr = bs.read_wav(tmp_path / "a" / "x.wav")
    assert sr == 16000 and np.array_equal(x, y)


def test_plan_chunks_cuts_in_silence_and_respects_max():
    parts = []
    for _ in range(6):  # 6 x (12 s speech + 1 s pause)
        parts += [tone(12), quiet(1.0)]
    samples = np.concatenate(parts)
    spans = bs.plan_chunks(samples)
    assert spans and all(s.duration <= 30.01 for s in spans)
    assert all(not s.hard_cut for s in spans)
    # Every cut lands inside a pause: the second of each pause is 12-13, 25-26, ...
    for s in spans[:-1]:
        phase = s.end % 13.0
        assert 11.9 <= phase <= 13.0 or phase < 0.1, s


def test_plan_chunks_hard_cut_and_drops_silence():
    spans = bs.plan_chunks(tone(65))  # no pause at all
    assert [s.hard_cut for s in spans[:2]] == [True, True]
    assert 29.8 <= spans[0].end <= 30.0
    assert bs.plan_chunks(quiet(60)) == []  # silence only
    assert bs.plan_chunks(tone(1.5)) == []  # shorter than min_keep


def test_cut_samples():
    x = np.arange(32000, dtype=np.int16)
    assert len(bs.cut_samples(x, 0.5, 1.0)) == 8000


def test_tight_span_follows_reference_words():
    words = [
        {"word": "a", "start": 9.0, "end": 9.5},  # outside
        {"word": "b", "start": 10.0, "end": 10.4},
        {"word": "c", "start": 10.5, "end": 11.0},
        {"word": "d", "start": 11.0, "end": 12.5},  # ends too late
    ]
    assert bs.tight_span(words, 10.0, 11.0) == (9.92, 11.08)
    assert bs.tight_span(words, 50.0, 51.0) is None


# --- sermon selection and registry ---------------------------------------------


def test_title_date_and_selection():
    assert bs.title_date("Gospel Message (4/12/26)") == "2026-04-12"
    assert bs.title_date("Conference") is None
    entries = []
    for m in range(4, 12):
        entries.append({"id": f"g{m:02d}", "title": f"Gospel Message ({m}/5/26)", "duration": 3600})
        entries.append({"id": f"t{m:02d}", "title": f"Teaching Message  ({m}/6/26)", "duration": 3600})
    entries += [
        {"id": "old", "title": "Gospel Message (3/22/26)", "duration": 3600},  # before the cut
        {"id": "short", "title": "Gospel Message (6/6/26)", "duration": 600},
        {"id": "conf", "title": "4 Conference 2026 - Saturday Gospel 10/17/26", "duration": 3600},
        {"id": "bapt", "title": "Gospel Message and Baptism (11/08/26)", "duration": 3600},
        {"id": "g05", "title": "Gospel Message (5/5/26)", "duration": 3600},
    ]
    sel = bs.select_new_sermons(entries, known={"g05"}, per_type=3)
    ids = {s["id"] for s in sel}
    assert not ids & {"old", "short", "conf", "bapt", "g05"}
    assert sum(s["type"] == "gospel" for s in sel) == 3 and sum(s["type"] == "ministry" for s in sel) == 3
    assert [s["date"] for s in sel] == sorted(s["date"] for s in sel)


def test_add_sermons_registry(tmp_path):
    reg = tmp_path / "reg.json"
    reg.write_text(
        json.dumps(
            {
                "sermons": [
                    {"id": "AAAAAAAAAAA", "split": "train", "title": "", "date": None, "type": "gospel", "flags": []}
                ]
            }
        )
    )
    new = [{"id": "BBBBBBBBBBB", "title": "T", "date": "2026-05-01", "type": "ministry"}]
    assert splits.add_sermons(new, "test", "fresh_2026h2", path=reg) == 1
    assert splits.add_sermons(new, "test", "fresh_2026h2", path=reg) == 0  # idempotent
    data = json.loads(reg.read_text())
    assert data["counts"] == {"train": 1, "test": 1}
    rec = {s["id"]: s for s in data["sermons"]}["BBBBBBBBBBB"]
    assert rec["split"] == "test" and rec["flags"] == ["fresh_2026h2"]
    with pytest.raises(ValueError):  # a training sermon never becomes a test sermon
        splits.add_sermons([{"id": "AAAAAAAAAAA"}], "test", path=reg)


def test_committed_registry_still_valid():
    reg = splits.load_sermon_registry()
    assert reg.ids("test") and not (reg.ids("test") & reg.ids("train"))


# --- rows, registry of sets -----------------------------------------------------


def test_make_row_is_schema_compatible(tmp_path):
    from evals import schema

    row = bs.make_row(id="x1", src="/a.wav", ref="hola", group="g", stratum="s", lang="es", ref_type="silver")
    p = tmp_path / "s.jsonl"
    sha = bs.write_jsonl(p, [row])
    seg = schema.load_dataset(p)[0]
    assert seg.lang_pair == "es-en" and seg.group == "g" and seg.refs == ("hola",)
    assert sha == splits.sha256_file(p)
    reg = tmp_path / "sets.json"
    bs.register_set("stt_x", p, 1, registry=reg)
    bs.register_set("stt_y", p, 1, registry=reg)
    data = json.loads(reg.read_text())
    assert set(data) == {"stt_x", "stt_y"} and data["stt_x"]["sha256"] == sha


# --- silver references (mock LLM) ----------------------------------------------


def make_clips(tmp_path, n):
    clips = []
    for i in range(n):
        p = tmp_path / f"clip{i}.wav"
        bs.write_wav(p, tone(0.2 + 0.01 * i))
        clips.append(p)
    return clips


class FakeLLM:
    """Stands in for llm.complete_json. Finds clips by their size and returns scripted text."""

    def __init__(self, clips, scripts):
        self.size = {p.stat().st_size: i for i, p in enumerate(clips)}
        self.scripts = scripts  # model -> {clip index: text}
        self.calls = []

    def __call__(self, model, prompt, schema, **kw):
        d = kw["add_dirs"][0]
        files = sorted(d.glob("c*.wav"))
        self.calls.append((model, len(files)))
        res = []
        for f in files:
            i = self.size[f.stat().st_size]
            text = self.scripts[model][i]
            r = {"file": f.name, "text": text}
            if "closer" in schema["properties"]["results"]["items"]["properties"]:
                r["closer"] = "A"
            res.append(r)
        return {"results": res}


def test_silver_agree_and_adjudicate(tmp_path):
    clips = make_clips(tmp_path, 3)
    ids = [f"c{i}" for i in range(3)]
    scripts = {
        "hydrogen-low": {0: "the grace of God is enough", 1: "we turn to Romans chapter eight", 2: "let us pray"},
        "neon-low": {0: "The grace of God is enough.", 1: "we turn to Romans chapter one", 2: "let us play now please"},
        "hydrogen-high": {0: "x", 1: "we turn to Romans chapter eight", 2: "let us pray"},
    }
    fake = FakeLLM(clips, scripts)
    out = bs.silver_references(ids, clips, "en", complete=fake, batch_size=2, workers=1)
    # clip 0: agree after normalization, no adjudication
    assert out[0]["adjudicated"] is False and out[0]["confidence"] == "high" and out[0]["agreement_wer"] == 0.0
    # clip 1: 1 of 5 words differs -> 0.2 > 0.10 -> adjudicated, final matches hydrogen draft
    assert out[1]["adjudicated"] and out[1]["ref"] == "we turn to Romans chapter eight"
    assert out[1]["confidence"] == "medium" and set(out[1]["drafts"]) == {"hydrogen-low", "neon-low"}
    assert out[2]["adjudicated"]
    # the adjudicator was called once per clip: two clips
    assert [c for c in fake.calls if c[0] == "hydrogen-high"] == [("hydrogen-high", 2)]


def test_silver_low_confidence_when_adjudicator_matches_neither(tmp_path):
    clips = make_clips(tmp_path, 1)
    scripts = {
        "hydrogen-low": {0: "one two three four five six"},
        "neon-low": {0: "alpha beta gamma delta epsilon zeta"},
        "hydrogen-high": {0: "completely different words here now ok"},
    }
    out = bs.silver_references(["a"], clips, "en", complete=FakeLLM(clips, scripts))
    assert out[0]["confidence"] == "low" and out[0]["adjudicated"]


def test_call_audio_rejects_wrong_file_names(tmp_path):
    clips = make_clips(tmp_path, 2)

    def bad(model, prompt, schema, **kw):
        return {"results": [{"file": "c02.wav", "text": "a"}, {"file": "c01.wav", "text": "b"}]}

    with pytest.raises(llm.JudgeError):
        bs._call_audio("hydrogen", "head", clips, bs.TRANSCRIBE_SCHEMA, complete=bad)


def test_batch_split_on_failure(tmp_path):
    clips = make_clips(tmp_path, 4)
    scripts = {"hydrogen-low": {i: f"clip number {i}" for i in range(4)}}
    fake = FakeLLM(clips, scripts)

    def flaky(model, prompt, schema, **kw):
        if len(list(kw["add_dirs"][0].glob("c*.wav"))) > 2:
            raise llm.JudgeError("too long")
        return fake(model, prompt, schema, **kw)

    out = bs.transcribe_clips("hydrogen-low", clips, "en", batch_size=4, workers=1, complete=flaky)
    assert out == [f"clip number {i}" for i in range(4)]


def test_batch_staging_dirs_are_removed(tmp_path, monkeypatch):
    monkeypatch.setenv("STARK_BIG_TMP", str(tmp_path / "big"))
    clips = make_clips(tmp_path, 1)
    fake = FakeLLM(clips, {"hydrogen-low": {0: "hi"}})
    bs.transcribe_clips("hydrogen-low", clips, complete=fake)
    assert list((tmp_path / "big" / "stt_batches").iterdir()) == []


# --- Deepgram audit -------------------------------------------------------------


def test_pick_audit_sample_and_summary(tmp_path):
    specs = [
        {
            "id": f"s{i}",
            "ref": "one two three four five",
            "whisper": "one two three four five" if i % 3 else "one x y z q",
        }
        for i in range(30)
    ]
    sample = bs.pick_audit_sample(specs, n_hard=5, n_random=4)
    assert [s["stratum"] for s in sample] == ["hard"] * 5 + ["random"] * 4
    assert all(s["disagreement"] == 0.8 for s in sample if s["stratum"] == "hard")
    clips = make_clips(tmp_path, len(sample))

    def judge(model, prompt, schema, **kw):
        files = sorted(kw["add_dirs"][0].glob("c*.wav"))
        return {"results": [{"file": f.name, "verdict": "A", "text": "one two three four five"} for f in files]}

    audit = bs.audit_deepgram(sample, clips, complete=judge)
    assert len(audit) == 9
    # verdict A maps to Deepgram or Whisper depending on the hash flip, never both
    assert {j["verdict"] for a in audit for j in a["judges"].values()} <= {"dg", "whisper"}
    summ = bs.summarize_audit(audit)
    assert summ["n"] == 9 and summ["by_sample"]["hard"]["n"] == 5


def test_summarize_audit_rates():
    rows = [
        {
            "sample": "random",
            "judges": {"hydrogen": {"verdict": "dg", "wer_vs_dg": 0.0}, "neon": {"verdict": "dg", "wer_vs_dg": 0.0}},
        },
        {
            "sample": "random",
            "judges": {
                "hydrogen": {"verdict": "whisper", "wer_vs_dg": 0.4},
                "neon": {"verdict": "neither", "wer_vs_dg": 0.2},
            },
        },
        {
            "sample": "random",
            "judges": {
                "hydrogen": {"verdict": "whisper", "wer_vs_dg": 0.4},
                "neon": {"verdict": "both", "wer_vs_dg": 0.0},
            },
        },
        {
            "sample": "hard",
            "judges": {
                "hydrogen": {"verdict": "both", "wer_vs_dg": 0.0},
                "neon": {"verdict": "both", "wer_vs_dg": 0.0},
            },
        },
    ]
    s = bs.summarize_audit(rows)
    r = s["by_sample"]["random"]
    assert r["hydrogen_dg_wrong"] == pytest.approx(2 / 3) and r["neon_dg_wrong"] == pytest.approx(1 / 3)
    assert r["both_dg_wrong"] == pytest.approx(1 / 3) and s["overall_estimate"] == pytest.approx(1 / 3)
    assert s["by_sample"]["hard"]["agree_dg_right"] == 1.0


# --- fresh chunk manifest ------------------------------------------------------


def test_chunk_sermon_and_build_silver_rows(tmp_path):
    wav = tmp_path / "Gospel_Message_(4_12_26)_8NArgUBnerM.wav"
    parts = []
    for _ in range(5):
        parts += [tone(11), quiet(1.0)]
    bs.write_wav(wav, np.concatenate(parts))
    chunks = bs.chunk_sermon(wav, "8NArgUBnerM", tmp_path / "audio")
    assert chunks and all(Path(c["src"]).exists() for c in chunks)
    assert chunks[0]["id"] == "fresh26_8NArgUBnerM_0000"
    sizes = {Path(c["src"]).stat().st_size: i for i, c in enumerate(chunks)}
    texts = {i: f"text of chunk {i}" for i in range(len(chunks))}

    def same(model, prompt, schema, **kw):
        files = sorted(kw["add_dirs"][0].glob("c*.wav"))
        return {"results": [{"file": f.name, "text": texts[sizes[f.stat().st_size]]} for f in files]}

    rows = bs.build_silver_rows(chunks, {"8NArgUBnerM": "gospel"}, complete=same, workers=1)
    assert len(rows) == len(chunks)
    r = rows[0]
    assert r["ref_type"] == "silver" and r["stratum"] == "gospel" and r["group"] == "8NArgUBnerM"
    assert r["confidence"] == "high" and set(r["drafts"]) == {"hydrogen-low", "neon-low"}
    assert r["refs"][0].startswith("text of chunk")


# --- Spanish and smoke ----------------------------------------------------------


def test_parse_fleurs_tsv():
    tsv = "1\ta.wav\tHola, mundo.\thola mundo\tph\t1000\tFEMALE\n2\tb.wav\tx\ty\n"
    rows = bs.parse_fleurs_tsv(tsv)
    assert rows == [{"uid": "1", "file": "a.wav", "raw": "Hola, mundo.", "norm": "hola mundo", "gender": "FEMALE"}]


def test_build_smoke_is_deterministic_and_mixed():
    en = [
        bs.make_row(
            id=f"e{i}",
            src="a",
            ref="x",
            group=f"g{i % 8}",
            stratum="gospel",
            ref_type="silver",
            duration=20.0,
            confidence="high",
        )
        for i in range(40)
    ]
    es = [
        bs.make_row(id=f"s{i}", src="a", ref="x", group="f", stratum="fleurs", lang="es", duration=9.0)
        for i in range(20)
    ]
    a, b = bs.build_smoke(en, es), bs.build_smoke(en, es)
    assert a == b and len(a) == 8
    assert sum(r["lang"] == "en" for r in a) == 6 and sum(r["lang"] == "es" for r in a) == 2
    assert len({r["group"] for r in a if r["lang"] == "en"}) == 6  # six different sermons


# --- llm additions --------------------------------------------------------------


def test_llm_add_dirs_argv_and_cache_salt(tmp_path, monkeypatch):
    sp, op = tmp_path / "s.json", tmp_path / "o.json"
    argv = llm._build_argv("agy", "M", "p", sp, op, [Path("/x"), Path("/y")])
    assert argv.count("--add-dir") == 2 and argv[argv.index("--add-dir") + 1] == "/x"
    assert "--add-dir" not in llm._build_argv("agy", "M", "p", sp, op)
    with pytest.raises(ValueError):
        llm._build_argv("codex", "", "p", sp, op, [Path("/x")])
    monkeypatch.setenv("STARK_LLM_JUDGE_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("STARK_LLM_JUDGE_LOG", str(tmp_path / "log.jsonl"))
    seen = []

    class P:
        returncode = 0
        stdout = json.dumps({"status": "SUCCESS", "structured_output": {"a": 1}, "usage": {"total_tokens": 1}})
        stderr = ""

    monkeypatch.setattr(llm.subprocess, "run", lambda argv, **kw: seen.append(argv) or P())
    schema = {"type": "object", "required": ["a"]}
    llm.complete_json("hydrogen", "p", schema, add_dirs=[tmp_path], cache_salt="one")
    llm.complete_json("hydrogen", "p", schema, add_dirs=[tmp_path], cache_salt="one")  # cached
    llm.complete_json("hydrogen", "p", schema, add_dirs=[tmp_path], cache_salt="two")  # new audio
    assert len(seen) == 2


def test_local_wavs_only_lists_logged_downloads(tmp_path):
    (tmp_path / "general").mkdir()
    (tmp_path / "general" / "Gospel_Message_(4_12_26)_8NArgUBnerM.wav").write_bytes(b"x")
    (tmp_path / "general" / "Teaching_Message_(4_19_26)_wreT3NNKq6U.wav").write_bytes(b"x")  # still converting
    (tmp_path / "download_log2.jsonl").write_text(
        json.dumps({"video_id": "8NArgUBnerM", "status": "downloaded"}) + "\n"
    )
    assert list(bs.local_wavs(tmp_path)) == ["8NArgUBnerM"]


def test_set_stats():
    rows = [
        bs.make_row(
            id="a",
            src="x",
            ref="r",
            group="g1",
            stratum="gospel",
            duration=36.0,
            confidence="high",
            agreement_wer=0.0,
            adjudicated=False,
        ),
        bs.make_row(
            id="b",
            src="x",
            ref="r",
            group="g2",
            stratum="ministry",
            duration=36.0,
            confidence="low",
            agreement_wer=0.3,
            adjudicated=True,
        ),
    ]
    s = bs.set_stats(rows)
    assert s["groups"] == 2 and s["hours"] == 0.02 and s["adjudication_rate"] == 0.5
    assert s["confidence"] == {"high": 1, "low": 1} and s["exact_agreement"] == 0.5
    assert bs.set_stats([]) == {"chunks": 0}


def test_blocked_references_are_repaired_or_dropped():
    assert bs.is_blocked(
        "Blocked by content safety filters (may contain material that resembles existing copyrighted works)."
    )
    assert bs.is_blocked("Paul says [Bible quotation omitted due to content safety filter].")
    assert bs.is_blocked("  ")
    assert not bs.is_blocked("Paul says the grace of God is enough.")
    base = {"id": "x", "confidence": "medium", "adjudicated": True}
    # final is blocked, one clean draft remains: use it, flag low confidence
    row = dict(base, refs=["[omitted due to filter]"], drafts={"h": "[omitted due to filter]", "n": "clean text here"})
    out = bs.finalize_row(row)
    assert out["refs"] == ["clean text here"] and out["confidence"] == "low" and out["single_judge"]
    assert out["blocked_drafts"] == ["h"]
    # both drafts blocked: unusable
    row = dict(base, refs=["blocked by x"], drafts={"h": "blocked by x", "n": "[removed]"})
    assert bs.finalize_row(row)["confidence"] == "unusable"
    # clean final stays; the blocked draft is only recorded
    row = dict(base, refs=["good final"], drafts={"h": "good final", "n": "[omitted]"})
    out = bs.finalize_row(row)
    assert out["refs"] == ["good final"] and out["confidence"] == "medium" and out["blocked_drafts"] == ["n"]


def test_fresh_manifest(tmp_path):
    (tmp_path / "general").mkdir()
    wav = tmp_path / "general" / "Gospel_Message_(4_12_26)_8NArgUBnerM.wav"
    wav.write_bytes(b"abc")
    row = {"video_id": "8NArgUBnerM", "status": "downloaded", "duration_seconds": 3800.04, "download_timestamp": "t"}
    (tmp_path / "download_log.jsonl").write_text(json.dumps(row) + "\n")
    sel = [
        {
            "id": "8NArgUBnerM",
            "title": "Gospel Message (4/12/26)",
            "date": "2026-04-12",
            "type": "gospel",
            "duration": 3801,
        },
        {"id": "wreT3NNKq6U", "title": "x", "date": "2026-04-19", "type": "ministry", "duration": 1},
    ]
    m = bs.fresh_manifest(sel, tmp_path)
    assert [x["id"] for x in m] == ["8NArgUBnerM"]
    assert m[0]["sha256"] == splits.sha256_file(wav) and m[0]["duration_seconds"] == 3800.0


def test_split_halves_balanced_by_type_and_date():
    sel = [{"id": f"{k}{i}", "type": k, "date": f"2026-0{i + 4}-01"} for k in ("gospel", "ministry") for i in range(6)]
    halves = bs.split_halves(sel)
    for k in ("gospel", "ministry"):
        got = [halves[f"{k}{i}"] for i in range(6)]
        assert got == ["dev", "test"] * 3  # alternates along the dates
    assert bs.split_halves(sel) == halves  # deterministic


def test_add_sermons_move_tagged_only(tmp_path):
    reg = tmp_path / "reg.json"
    reg.write_text(json.dumps({"sermons": [{"id": "T" * 11, "split": "train", "type": "x", "flags": []}]}))
    e = [{"id": "N" * 11, "type": "gospel"}]
    splits.add_sermons(e, "test", "fresh_2026h2", path=reg)
    splits.add_sermons(e, "dev", "fresh_2026h2", path=reg, move_tagged=True)
    data = {s["id"]: s for s in json.loads(reg.read_text())["sermons"]}
    assert data["N" * 11]["split"] == "dev"
    with pytest.raises(ValueError):
        splits.add_sermons(e, "test", "fresh_2026h2", path=reg)  # no move without the flag
    with pytest.raises(ValueError):  # untagged train sermon never moves
        splits.add_sermons([{"id": "T" * 11}], "dev", "fresh_2026h2", path=reg, move_tagged=True)

"""The strict two-judge approval check and the SFT v3 builder logic. LLM calls are mocked."""

import copy
import json

import pytest

from tools.merge_corrections import merge_translation
from tools.review_data import atomic_jsonl
from training import build_sft_v3 as b
from training import label_approval as la


def verdict(*sev):
    return {
        "model_id": "m",
        "errors": [{"span": "x", "category": "accuracy", "severity": s, "explanation": ""} for s in sev],
    }


def approved_row(es="Gracia", **over):
    row = {
        "en": "Grace", "es": es, "label_source": la.LABEL_SOURCE, "approved_by": ["hydrogen", "neon-high"],
        "approval": {"judges": {"hydrogen": verdict(), "neon-high": verdict("minor")}, "prompt_sha256": "p",
                     "date": "2026-12-16", "text_sha256": la.text_sha256(es)},
        "approval_record": "r1",
    }  # fmt: skip
    row.update(over)
    return row


def record(row):
    return {
        "id": row["approval_record"],
        "text_sha256": row["approval"]["text_sha256"],
        "judges": row["approval"]["judges"],
    }


def test_valid_row_passes_with_and_without_sidecar():
    row = approved_row()
    la.validate_row(row)
    la.validate_row(row, {"r1": record(row)})


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda r: r.update(label_source="human_approved"), "label_source"),
        (lambda r: r.update(approved_by=["hydrogen"]), "approved_by"),
        (lambda r: r["approval"]["judges"].pop("neon-high"), "neon-high"),
        (lambda r: r["approval"]["judges"].update({"neon-high": verdict("major")}), "major"),
        (lambda r: r["approval"]["judges"].update({"hydrogen": verdict("critical")}), "critical"),
        (lambda r: r.update(es="Otra cosa"), "changed"),
        (lambda r: r.pop("approval_record"), "approval_record"),
        (lambda r: r["approval"].pop("prompt_sha256"), "prompt_sha256"),
        (lambda r: r["approval"]["judges"]["hydrogen"].update(model_id=""), "model_id"),
    ],
)
def test_validate_row_rejects(mutate, match):
    row = approved_row()
    mutate(row)
    with pytest.raises(ValueError, match=match):
        la.validate_row(row)


def test_sidecar_record_must_exist_and_agree():
    row = approved_row()
    with pytest.raises(ValueError, match="no sidecar record"):
        la.validate_row(row, {})
    rec = record(row)
    rec["text_sha256"] = "other"
    with pytest.raises(ValueError, match="other text"):
        la.validate_row(row, {"r1": rec})
    rec = copy.deepcopy(record(row))
    rec["judges"]["neon-high"] = verdict()  # sidecar says no minor error, row says one
    with pytest.raises(ValueError, match="disagrees"):
        la.validate_row(row, {"r1": rec})


def test_merge_accepts_llm_approved_label_and_refuses_a_bad_one(tmp_path):
    good = {"en": "Grace", "es": "Gracia", "sample_id": "s1", "session_kind": "live", "source_lang": "en",
            "revision": 2, **{k: v for k, v in approved_row().items() if k not in ("en", "es")}}  # fmt: skip
    p = tmp_path / "c.jsonl"
    atomic_jsonl(p, [good])
    merge_translation(p, tmp_path / "train.jsonl")
    bad = {**good, "approval": {**good["approval"], "judges": {"hydrogen": verdict(), "neon-high": verdict("major")}}}
    atomic_jsonl(p, [bad])
    with pytest.raises(ValueError, match="major"):
        merge_translation(p, tmp_path / "train2.jsonl")


# --- builder -----------------------------------------------------------------


def fake_complete(major_ids=(), repaired_ok=True):
    """A fake ``complete_json``: judges flag ``major_ids`` unless the text has been repaired."""

    def complete(model, prompt, schema, **kw):
        lines = [json.loads(x) for x in prompt.splitlines() if x.startswith("{")]
        if "errors" in schema["properties"]["results"]["items"]["properties"]:
            res = []
            for it in lines:
                bad = (
                    it["id"] in major_ids and not it["HYP (Spanish)"].endswith("!")
                    if repaired_ok
                    else it["id"] in major_ids
                )
                res.append(
                    {
                        "id": it["id"],
                        "errors": [{"span": "s", "category": "accuracy", "severity": "major", "explanation": "e"}]
                        if bad
                        else [],
                    }
                )
            return {"results": res}
        return {"results": [{"id": it["id"], "es": it["draft"] + "!"} for it in lines]}

    return complete


def test_approve_repairs_then_drops(monkeypatch):
    monkeypatch.setattr(
        b.llm, "batch_json", lambda m, items, bp, schema, **kw: fake_complete()(m, bp(items), schema)["results"]
    )
    items = [{"id": f"a{i}", "en": "Grace", "prev": "", "es": "Gracia"} for i in range(4)]
    recs, drops = b.approve(items, complete=fake_complete(major_ids={"a1"}))
    assert {r["id"] for r in recs} == {"a0", "a1", "a2", "a3"}
    fixed = next(r for r in recs if r["id"] == "a1")
    assert fixed["repaired"] and fixed["es"] == "Gracia!" and fixed["first_round"]["hydrogen"]["has_major"]
    assert not drops
    # a repair that does not help is dropped
    recs, drops = b.approve(items, complete=fake_complete(major_ids={"a2"}, repaired_ok=False))
    assert [d["id"] for d in drops] == ["a2"] and len(recs) == 3


def test_approval_fields_pass_the_guard(monkeypatch):
    rec = {"id": "x", "es": "Gracia", "repaired": False, "prompt_sha256": "p", "date": "2026-12-16",
           "text_sha256": la.text_sha256("Gracia"),
           "judges": {"hydrogen": {**verdict(), "has_major": False}, "neon-high": {**verdict("minor"), "has_major": False}}}  # fmt: skip
    row = {"en": "Grace", "es": "Gracia", **b.approval_fields(rec)}
    la.validate_row(row, {"x": rec})


def test_prompt_hash_is_stable():
    assert b.prompt_hash() == b.prompt_hash() and len(b.prompt_hash()) == 64


def test_verse_v3_drops_held_out_chapters(tmp_path, monkeypatch):
    class VS:
        def split_of(self, v):
            return {1: "test", 2: "dev"}.get(v)

    src = tmp_path / "v2.jsonl"
    atomic_jsonl(src, [{"en": "a", "es": "b", "verse_id": i} for i in (1, 2, 3, 4)])
    monkeypatch.setattr(b.sp, "resolve_data", lambda rel: src)
    monkeypatch.setattr(b.sp, "load_verse_split", lambda: VS())
    res = b.verse_v3(tmp_path)
    assert (res["dropped_test"], res["dropped_dev"], res["v3_rows"]) == (1, 1, 2)


def test_trainer_requires_approval_when_asked(tmp_path):
    from training import train_gemma4 as tg

    good = approved_row()
    plain = {"en": "Grace", "es": "Gracia"}
    tg.check_approval([plain, good], require=False, records_path=None, label="t")  # plain rows are legacy
    with pytest.raises(ValueError, match="label_source"):
        tg.check_approval([plain, good], require=True, records_path=None, label="t")
    bad = approved_row(approved_by=["hydrogen"])  # carries an LLM label, so it is always checked
    with pytest.raises(ValueError, match="approved_by"):
        tg.check_approval([bad], require=False, records_path=None, label="t")
    side = tmp_path / "rec.jsonl"
    side.write_text(json.dumps(record(good)) + "\n")
    tg.check_approval([good], require=True, records_path=side, label="t")
    side.write_text("")
    with pytest.raises(ValueError, match="no sidecar record"):
        tg.check_approval([good], require=True, records_path=side, label="t")

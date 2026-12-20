"""Tests for the Cohere LoRA recipe: the decontamination guard, segments, prompts and the adapter option.

No model loads and no torch: the recipe keeps heavy imports inside the training function.
"""

from __future__ import annotations

import json
import sys
import types
from unittest.mock import MagicMock

import pytest

from evals import splits as sp
from evals.stt_candidates import cohere
from training import train_cohere_lora as tcl

TRAIN_ID, DEV_ID, TEST_ID, NEW_ID = "AAAAAAAAAAA", "BBBBBBBBBBB", "CCCCCCCCCCC", "DDDDDDDDDDD"


def _registry():
    sermons = [{"id": TRAIN_ID, "split": "train"}, {"id": DEV_ID, "split": "dev"}, {"id": TEST_ID, "split": "test"}]
    return sp.SermonRegistry(data={"sermons": sermons}, by_id={s["id"]: s for s in sermons})


def _row(vid, i=0, **kw):
    return {"file_name": f"Some_Title_{vid}_{i:05d}.wav", "transcription": "hello there friends", **kw}


def test_filter_drops_dev_test_and_unregistered_and_counts():
    rows = [_row(TRAIN_ID), _row(TRAIN_ID, 1), _row(DEV_ID), _row(TEST_ID), _row(NEW_ID)]
    kept, counts = tcl.filter_rows(rows, _registry())
    assert [r["file_name"] for r in kept] == [r["file_name"] for r in rows[:2]]
    assert counts == {"train": 2, "dev": 1, "test": 1, "unregistered": 1, "nosermon_dropped": 0, "nosermon_kept": 0}


def test_no_sermon_rows_kept_only_with_known_nonsermon_source():
    rows = [
        {"file_name": "x.wav", "transcription": "t"},
        {"file_name": "h.wav", "transcription": "t", "source": "hymn"},
    ]
    kept, counts = tcl.filter_rows(rows, _registry())
    assert kept == rows[1:]
    assert counts["nosermon_dropped"] == 1 and counts["nosermon_kept"] == 1


def test_guard_refuses_dev_or_test_sermon_row():
    reg = _registry()
    with pytest.raises(tcl.LeakError):
        tcl.assert_no_leak([_row(TRAIN_ID), _row(DEV_ID)], reg)
    with pytest.raises(tcl.LeakError):
        tcl.assert_no_leak([_row(TEST_ID)], reg)
    tcl.assert_no_leak([_row(TRAIN_ID)], reg)


def test_val_split_is_by_sermon_and_stable():
    ids = [f"s{i:02d}" for i in range(20)]
    a, b = tcl.split_val_sermons(ids, 0.1, seed=1)
    assert len(b) == 2 and not set(a) & set(b) and sorted(a + b) == ids
    assert tcl.split_val_sermons(ids, 0.1, seed=1) == (a, b)


def test_segments_merge_short_utterances_and_cap_length():
    dg = {
        "segments": [
            {"text": "First sentence is here.", "start": 0.0, "end": 4.0, "confidence": 0.99},
            {"text": "Second one follows it.", "start": 4.2, "end": 8.0, "confidence": 0.99},
            {"text": "A far later sentence now.", "start": 30.0, "end": 34.0, "confidence": 0.99},
            {"text": "Low confidence text here.", "start": 40.0, "end": 44.0, "confidence": 0.2},
        ]
    }
    segs = tcl.build_segments(dg, max_s=10.0, max_gap_s=1.0, min_s=1.0, min_chars=10, min_conf=0.8)
    assert [(s["start"], s["end"]) for s in segs] == [(0.0, 8.0), (30.0, 34.0)]
    assert segs[0]["text"] == "First sentence is here. Second one follows it."


def test_prompt_matches_chat_template_with_language_and_transcript():
    p = tcl.training_prompt("<|startofcontext|><|startoftranscript|><|pnc|><|verbatim|><|es|>", "hola amigos")
    assert p == "<|startofcontext|><|startoftranscript|><|pnc|><|verbatim|><|es|>hola amigos<|endoftext|>"


def test_manifest_has_hashes_and_excluded_ids(tmp_path):
    reg_path = tmp_path / "reg.json"
    reg_path.write_text("{}")
    m = tcl.build_manifest(
        dataset=tmp_path, dataset_sha="abc", registry_path=reg_path, counts={"train": 1}, excluded=[DEV_ID]
    )
    assert m["dataset_sha256"] == "abc" and m["excluded_sermon_ids"] == [DEV_ID]
    assert len(m["registry_sha256"]) == 64 and m["counts"] == {"train": 1}


def test_prepare_refuses_to_overwrite_out(tmp_path):
    (tmp_path / "out").mkdir()
    with pytest.raises(SystemExit):
        tcl.main(["--dataset", str(tmp_path), "--out", str(tmp_path / "out"), "--dry-run"])


def _cohere_lora_run(monkeypatch, **opts):
    from tests.test_evals_stt_candidates import _cohere_fakes

    model, _ = _cohere_fakes(monkeypatch)
    peft = types.ModuleType("peft")
    merged = MagicMock(device="cpu", dtype="bf16")
    wrapped = MagicMock(merge_and_unload=lambda: merged)
    peft.PeftModel = MagicMock(from_pretrained=MagicMock(return_value=wrapped))
    monkeypatch.setitem(sys.modules, "peft", peft)
    c = cohere.CohereTranscribe()
    c.load("cpu", **opts)
    return c, peft, merged, model


def test_cohere_lora_loads_adapter_and_merges(monkeypatch):
    c, peft, merged, _ = _cohere_lora_run(monkeypatch, lora="/ad/dir")
    peft.PeftModel.from_pretrained.assert_called_once()
    assert peft.PeftModel.from_pretrained.call_args.args[1] == "/ad/dir"
    assert c.model is merged
    assert c.decoding()["lora"] == "/ad/dir"


def test_cohere_without_lora_does_not_touch_peft(monkeypatch):
    c, peft, _, model = _cohere_lora_run(monkeypatch)
    peft.PeftModel.from_pretrained.assert_not_called()
    assert c.model is model and "lora" not in c.decoding()


def test_json_roundtrip_of_counts():
    assert json.loads(json.dumps(tcl.empty_counts()))["train"] == 0


def test_training_load_disables_hub_kernels():
    # transformers 5.27 turns hub kernels on by default when `kernels` is installed; model.train() then
    # downloads unpinned kernels (job 118 failed on the hub rate limit). The recipe must turn them off.
    assert tcl.MODEL_LOAD_KWARGS["use_kernels"] is False
    assert tcl.HUB_KERNELS_ENV == ("USE_HUB_KERNELS", "NO")


def test_segments_do_not_bridge_a_dropped_low_confidence_segment():
    dg = {
        "segments": [
            {"text": "First sentence is here.", "start": 0.0, "end": 4.0, "confidence": 0.99},
            {"text": "Spoken but unreliable words.", "start": 4.2, "end": 4.6, "confidence": 0.2},
            {"text": "Third sentence follows it.", "start": 4.8, "end": 8.8, "confidence": 0.99},
        ]
    }
    segs = tcl.build_segments(dg, max_s=20.0, max_gap_s=1.0, min_s=1.0, min_chars=10, min_conf=0.8)
    assert [(s["start"], s["end"]) for s in segs] == [(0.0, 4.0), (4.8, 8.8)]


def test_segments_do_not_bridge_an_empty_segment():
    dg = {
        "segments": [
            {"text": "First sentence is here.", "start": 0.0, "end": 4.0, "confidence": 0.99},
            {"text": "  ", "start": 4.2, "end": 4.6, "confidence": 0.99},
            {"text": "Third sentence follows it.", "start": 4.8, "end": 8.8, "confidence": 0.99},
        ]
    }
    segs = tcl.build_segments(dg, max_s=20.0, max_gap_s=1.0, min_s=1.0, min_chars=10)
    assert [(s["start"], s["end"]) for s in segs] == [(0.0, 4.0), (4.8, 8.8)]


def _val_rows():
    return [{"stem": f"s{k}", "i": i} for k, n in ((0, 30), (1, 5), (2, 12)) for i in range(n)]


def test_sample_val_spreads_over_all_sermons_and_is_deterministic():
    rows = _val_rows()
    a = tcl.sample_val(rows, 9, seed=3)
    assert a == tcl.sample_val(rows, 9, seed=3)
    assert len(a) == 9
    assert {r["stem"] for r in a} == {"s0", "s1", "s2"}
    assert tcl.val_sample_counts(a) == {"s0": 3, "s1": 3, "s2": 3}
    assert a != rows[:9]


def test_sample_val_handles_small_sermons_and_oversized_n():
    rows = _val_rows()
    assert len(tcl.sample_val(rows, 1000, seed=1)) == len(rows)
    counts = tcl.val_sample_counts(tcl.sample_val(rows, 30, seed=1))
    assert counts == {"s0": 13, "s1": 5, "s2": 12}
    assert tcl.sample_val(rows, 0, seed=1) == []


def test_checkpoint_dir_is_per_step_and_sorts_in_order(tmp_path):
    assert tcl.checkpoint_dir(tmp_path, 25).name == "adapter_step00025"
    names = [tcl.checkpoint_dir(tmp_path, s).name for s in (5, 100, 20)]
    assert sorted(names) == [tcl.checkpoint_dir(tmp_path, s).name for s in (5, 20, 100)]

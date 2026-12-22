"""W17 trainer recipe: pinned replay dataset revision and the warmup flag."""

from __future__ import annotations

import importlib
import sys
from unittest.mock import MagicMock

import pytest

from tools.training_preflight import parse_trainer_args


@pytest.fixture
def tw(monkeypatch):
    """Import training.train_whisper with its heavy modules replaced by mocks."""
    for name in ("torch", "torch.utils", "torch.utils.data", "datasets", "peft", "transformers"):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    monkeypatch.delitem(sys.modules, "training.train_whisper", raising=False)
    return importlib.import_module("training.train_whisper")


def test_warmup_ratio_flag_defaults_to_none_and_parses():
    assert parse_trainer_args("train_whisper.py", []).warmup_ratio is None
    assert parse_trainer_args("train_whisper.py", ["--warmup-ratio", "0.1"]).warmup_ratio == 0.1


def test_warmup_kwargs_keep_500_steps_without_a_ratio(tw):
    assert tw.warmup_kwargs(None) == {"warmup_steps": 500}
    # transformers 5 has no warmup_ratio: a float warmup_steps < 1 is the ratio of all steps
    assert tw.warmup_kwargs(0.1) == {"warmup_steps": 0.1}


def test_w17_recipe_passes_warmup_ratio():
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / "training" / "run_w17_curriculum.sh").read_text()
    assert "--warmup-ratio 0.1" in text


def test_replay_dataset_is_loaded_at_the_pinned_revision(tw, monkeypatch):
    load = MagicMock(side_effect=RuntimeError("stop after the call"))
    monkeypatch.setattr(tw, "load_dataset", load)
    try:
        tw.prepare_mixed_dataset(MagicMock(), MagicMock(), replay_ratio=0.3, require_replay=True)
    except RuntimeError:
        pass
    assert load.call_args.kwargs["revision"] == tw.LIBRISPEECH_REVISION
    assert tw.LIBRISPEECH_REVISION == "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"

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


def _snapshot(tmp_path, name=None):
    rev = name or "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"
    snap = tmp_path / "datasets--openslr--librispeech_asr" / "snapshots" / rev
    shards = snap / "clean" / "train.100"
    shards.mkdir(parents=True)
    for n in ("0001", "0000"):
        (shards / f"{n}.parquet").write_bytes(b"")
    return snap


def test_replay_files_come_from_the_pinned_hub_snapshot_in_shard_order(tw, tmp_path, monkeypatch):
    _snapshot(tmp_path)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    files = tw.librispeech_replay_files()
    assert [f.name for f in files] == ["0000.parquet", "0001.parquet"]
    assert tw.LIBRISPEECH_REVISION == "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"


def test_replay_files_reject_a_snapshot_at_another_revision(tw, tmp_path):
    snap = _snapshot(tmp_path, "deadbeef")
    with pytest.raises(FileNotFoundError, match="71cacbfb"):
        tw.librispeech_replay_files(snap)


def test_replay_files_fail_when_the_snapshot_is_missing(tw, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        tw.librispeech_replay_files()


def test_required_replay_raises_when_the_snapshot_is_missing(tw, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    with pytest.raises(RuntimeError, match="Required replay"):
        tw.prepare_mixed_dataset(MagicMock(), MagicMock(), replay_ratio=0.3, require_replay=True)


def test_replay_loads_the_first_2000_parquet_rows(tw, tmp_path, monkeypatch):
    snap = _snapshot(tmp_path)
    load = MagicMock(side_effect=RuntimeError("stop after the call"))
    monkeypatch.setattr(tw, "load_dataset", load)
    with pytest.raises(RuntimeError):
        tw.prepare_mixed_dataset(
            MagicMock(), MagicMock(), replay_ratio=0.3, require_replay=True, replay_parquet_dir=snap
        )
    assert load.call_args.args[0] == "parquet"
    assert load.call_args.kwargs["split"] == "train[:2000]"
    assert [p.rsplit("/", 1)[1] for p in load.call_args.kwargs["data_files"]] == ["0000.parquet", "0001.parquet"]


class _FakeSoundfile:
    """soundfile is mocked in conftest; record what decode_audio passes to read()."""

    def __init__(self, rate):
        self.rate = rate
        self.sources = []

    def read(self, source, dtype=None):
        self.sources.append(source)
        assert dtype == "float32"
        return [0.0] * 1600, self.rate


def test_decode_audio_reads_bytes_with_soundfile(tw, monkeypatch):
    fake = _FakeSoundfile(16000)
    monkeypatch.setattr(tw, "sf", fake)
    arr, sr = tw.decode_audio({"bytes": b"RIFF", "path": None})
    assert sr == 16000 and len(arr) == 1600
    assert fake.sources[0].read() == b"RIFF"  # a BytesIO over the stored bytes


def test_decode_audio_reads_a_path_when_bytes_are_missing(tw, monkeypatch):
    fake = _FakeSoundfile(16000)
    monkeypatch.setattr(tw, "sf", fake)
    tw.decode_audio({"bytes": None, "path": "/x/a.flac"})
    assert fake.sources == ["/x/a.flac"]


def test_decode_audio_rejects_other_sampling_rates(tw, monkeypatch):
    monkeypatch.setattr(tw, "sf", _FakeSoundfile(44100))
    with pytest.raises(ValueError, match="16000"):
        tw.decode_audio({"bytes": b"RIFF", "path": None})


def test_empty_eval_split_counts_as_absent(tw):
    splits = {"train": [1] * 5, "test": []}
    assert tw.pick_eval_split_name(splits) is None
    assert tw.pick_eval_split_name({"train": [1] * 5, "test": [1, 2]}) == "test"
    assert tw.pick_eval_split_name({"train": [1], "eval": [], "validation": [1]}) == "validation"


def test_w17_recipe_stops_before_registration_and_uses_the_cache():
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / "training" / "run_w17_curriculum.sh").read_text()
    assert "manage_adapters.py register" not in text
    assert "--preprocess-cache" in text
    assert '--intermediate "$STARK_W17_INTERMEDIATE"' in text
    assert "registration" in text


def test_replay_map_runs_in_process(tw, tmp_path, monkeypatch):
    """datasets 4.8.5 forks an mp.Pool for any num_proc >= 1; after CUDA init the worker hangs (job 190)."""
    snap = _snapshot(tmp_path)
    general = MagicMock()
    monkeypatch.setattr(tw, "load_dataset", MagicMock(return_value=general))
    tw.prepare_mixed_dataset(MagicMock(), MagicMock(), replay_ratio=0.3, require_replay=True, replay_parquet_dir=snap)
    mapper = general.cast_column.return_value.map
    assert mapper.called
    assert mapper.call_args.kwargs.get("num_proc") is None


def test_no_dataset_map_in_the_trainer_forks_a_pool():
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / "training" / "train_whisper.py").read_text()
    assert "num_proc=1" not in text


def test_base_load_kwargs_quantize_only_for_int8(tw):
    """bf16 skips the bnb 8-bit base: DoRA on Linear8bitLt ran ~60 s/step, GPU mostly idle (job 191)."""
    int8 = tw.base_load_kwargs("int8")
    assert "quantization_config" in int8 and int8["device_map"] == "auto"
    bf16 = tw.base_load_kwargs("bf16")
    assert "quantization_config" not in bf16 and bf16["device_map"] == "auto"
    with pytest.raises(ValueError):
        tw.base_load_kwargs("fp8")


def test_max_steps_kwargs(tw):
    assert tw.max_steps_kwargs(None) == {}
    assert tw.max_steps_kwargs(20) == {"max_steps": 20}
    with pytest.raises(ValueError):
        tw.max_steps_kwargs(0)


def test_train_log_line_names_step_and_loss(tw):
    line = tw.train_log_line(10, {"loss": 0.31, "grad_norm": 1.2, "learning_rate": 1e-5})
    assert line.startswith("train step 10:") and "loss=0.31" in line and "learning_rate=1e-05" in line


def test_new_flags_parse_for_the_preflight():
    args = parse_trainer_args("train_whisper.py", ["--base-dtype", "bf16", "--max-steps", "20"])
    assert args.base_dtype == "bf16" and args.max_steps == 20
    assert parse_trainer_args("train_whisper.py", []).base_dtype == "int8"


def test_trainer_normalises_loss_over_accumulation(monkeypatch):
    """Whisper's forward takes **kwargs but ignores num_items_in_batch; transformers 5 then skips the
    division by the accumulation steps, so loss and gradients were grad_accum times too large (job 192)."""

    class StubTrainer:
        def __init__(self, *args, **kwargs):
            self.model_accepts_loss_kwargs = True

    for name in ("torch", "torch.utils", "torch.utils.data", "datasets", "peft"):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    transformers = MagicMock()
    transformers.Seq2SeqTrainer = StubTrainer
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.delitem(sys.modules, "training.train_whisper", raising=False)
    tw = importlib.import_module("training.train_whisper")
    assert tw.AccentBalancedTrainer().model_accepts_loss_kwargs is False

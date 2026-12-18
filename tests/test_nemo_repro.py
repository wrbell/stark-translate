"""`scripts/cuda/nemo_cudnn_repro.sh` DRY mode and `evals.nemo_repro.run_repro`. No model, no torch."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from evals import nemo_repro

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "cuda" / "nemo_cudnn_repro.sh"


def _run(out, **env):
    base = {k: v for k, v in os.environ.items() if k not in ("OUT", "SET", "CLIP_ID")}
    base.update(DRY="1", OUT=str(out), **env)
    return subprocess.run(["bash", str(SCRIPT)], env=base, capture_output=True, text=True, timeout=60)


def test_dry_prints_four_runs_with_the_cudnn_flag(tmp_path):
    out = tmp_path / "out"
    r = _run(out)
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    assert len(lines) == 4
    got = [(ln.split("--candidate ")[1].split()[0], ln.split("--cudnn ")[1].split()[0]) for ln in lines]
    assert got == [("parakeet-v3", "on"), ("parakeet-v3", "off"), ("canary-v2", "on"), ("canary-v2", "off")]
    assert all("stark-nemo/bin/python -m evals.nemo_repro" in ln for ln in lines)
    assert len({ln.split("--out-file ")[1].split()[0] for ln in lines}) == 4
    assert not out.exists()  # a dry run writes nothing


def test_clip_id_is_passed_through(tmp_path):
    r = _run(tmp_path / "out", CLIP_ID="abc")
    assert all("--clip-id abc" in ln for ln in r.stdout.splitlines())


def test_existing_output_is_never_overwritten(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    keep = out / "canary-v2__cudnn-off.json"
    keep.write_text("keep")
    r = _run(out)
    assert r.returncode == 2 and "refusing to overwrite" in r.stderr
    assert keep.read_text() == "keep" and r.stdout == ""


class _Cand:
    name = "fake"

    def __init__(self, fail=None):
        self.fail = fail

    def load(self, device, **opts):
        pass

    def transcribe(self, paths, lang):
        if self.fail:
            raise self.fail
        return ["hello"]


def test_run_repro_records_transcript_and_exception():
    clip = {"id": "c", "audio": "a.wav", "lang": "en"}
    ok = nemo_repro.run_repro(_Cand(), "cuda", clip, {})
    assert ok["status"] == "ok" and ok["transcript"] == "hello"
    bad = nemo_repro.run_repro(_Cand(RuntimeError("CUDA driver error: unknown error\nmore")), "cuda", clip, {})
    assert bad["status"] == "error" and bad["exception_class"] == "RuntimeError"
    assert bad["exception_first_line"] == "CUDA driver error: unknown error"


def test_find_clip(tmp_path):
    s = tmp_path / "s.jsonl"
    s.write_text('{"id": "a", "src": "x.wav", "lang": "en"}\n{"id": "b", "audio": "y.wav"}\n')
    assert nemo_repro.find_clip(str(s), "b") == {"id": "b", "audio": "y.wav", "lang": "en"}


def test_expandable_off_runs_cudnn_on_only_with_its_own_files(tmp_path):
    r = _run(tmp_path / "out", EXPANDABLE="off", CUDNN_MODES="on")
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    assert len(lines) == 2 and all("--cudnn on" in ln and "--expandable off" in ln for ln in lines)
    assert all("__exp-off.json" in ln.split("--out-file ")[1] for ln in lines)


def test_disable_expandable_segments_stops_nemo_turning_them_on():
    from types import SimpleNamespace

    calls = []
    dl = SimpleNamespace(maybe_set_cuda_expandable_segments=lambda enabled: calls.append("nemo"))
    mem = SimpleNamespace(_set_allocator_settings=lambda s: calls.append(s))
    torch = SimpleNamespace(cuda=SimpleNamespace(memory=mem))
    nemo_repro.disable_expandable_segments(dl, torch)
    dl.maybe_set_cuda_expandable_segments(enabled=True)
    assert calls == ["expandable_segments:False"]

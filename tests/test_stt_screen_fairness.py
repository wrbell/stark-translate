"""Fair STT screens: batch-1 latency for every candidate, full dev set by default, stride warning."""

from __future__ import annotations

import json
from pathlib import Path

from evals import run_stt_screen
from tests.test_evals_stt_candidates import FakeCandidate, _write_set, fake_soundfile, wavs  # noqa: F401  (fixtures)

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "cuda" / "run_stt_screens.sh"


def _rows(paths):
    return [{"id": f"r{i}", "audio": w, "ref": "x", "lang": "en", "raw": ""} for i, w in enumerate(paths * 4)]


def test_latency_pass_runs_one_clip_at_a_time(wavs):  # noqa: F811
    cand = FakeCandidate()
    cand.load("cpu", batch_size=8)  # the quality batch size must not leak into the latency pass
    cand.batches.clear()
    res = run_stt_screen.run_latency_pass(cand, _rows(wavs), n=6, seed=1)
    assert res["n"] == 6 and res["batch_size"] == 1
    assert all(len(b[0]) == 1 for b in cand.batches)
    assert len(cand.batches) >= 6  # warm-up calls may add more
    assert res["latency_ms"]["p50"] is not None and res["latency_ms"]["p95"] is not None
    assert res["rtf"] >= 0


def test_latency_sample_is_seeded_and_the_same_for_two_candidates(wavs):  # noqa: F811
    rows = _rows(wavs)
    a = run_stt_screen.latency_sample(rows, 7, seed=3)
    b = run_stt_screen.latency_sample(list(rows), 7, seed=3)
    assert [r["id"] for r in a] == [r["id"] for r in b]
    assert len(run_stt_screen.latency_sample(rows, 10_000, seed=3)) == len(rows)


def test_main_reports_batch1_latency_and_decoding(tmp_path, wavs, monkeypatch):  # noqa: F811
    data = tmp_path / "s.jsonl"
    _write_set(data, [{"id": f"r{i}", "audio": w, "ref": "x", "lang": "en"} for i, w in enumerate(wavs)])
    monkeypatch.setattr("evals.stt_candidates.get_candidate", lambda name: FakeCandidate())
    out = tmp_path / "o"
    argv = ["--candidate", "f", "--set", str(data), "--out", str(out), "--device", "cpu", "--batch-size", "4"]
    assert run_stt_screen.main([*argv, "--latency-n", "3"]) == 0
    s = json.loads((out / "f__s.summary.json").read_text())
    assert s["latency_b1"]["batch_size"] == 1 and s["latency_b1"]["n"] == 3
    assert s["decoding"]["quality_batch_size"] == 4 and s["decoding"]["latency_batch_size"] == 1
    assert "stride_warning" not in s
    assert (out / "f__s.latency_b1.jsonl").exists()


def test_stride_above_one_puts_a_warning_in_the_report(tmp_path, wavs, monkeypatch):  # noqa: F811
    data = tmp_path / "s.jsonl"
    _write_set(data, [{"id": f"r{i}", "audio": w, "ref": "x", "lang": "en"} for i, w in enumerate(wavs)])
    monkeypatch.setattr("evals.stt_candidates.get_candidate", lambda name: FakeCandidate())
    out = tmp_path / "o"
    run_stt_screen.main(["--candidate", "f", "--set", str(data), "--out", str(out), "--device", "cpu", "--stride", "2"])
    s = json.loads((out / "f__s.summary.json").read_text())
    assert "SMOKE" in s["stride_warning"] and s["stride"] == 2 and s["set_rows_total"] == 5


def test_script_default_stride_is_one_and_includes_common_voice_dev():
    text = SCRIPT.read_text()
    assert 'STRIDE="${STRIDE:-1}"' in text
    assert "common_voice_dev.jsonl" in text


def test_batch1_vram_is_measured_around_the_latency_pass_only(tmp_path, wavs, monkeypatch):  # noqa: F811
    data = tmp_path / "s.jsonl"
    _write_set(data, [{"id": f"r{i}", "audio": w, "ref": "x", "lang": "en"} for i, w in enumerate(wavs)])
    monkeypatch.setattr("evals.stt_candidates.get_candidate", lambda name: FakeCandidate())

    order = []

    class Vram:
        def __init__(self, name, peak):
            self.name, self.peak, self.result = name, peak, {}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            order.append(self.name)
            self.result = {"max_mib": self.peak}

    made = iter([Vram("outer", 9000), Vram("inner", 5000)])
    monkeypatch.setattr(run_stt_screen, "VramPeak", lambda: next(made))
    monkeypatch.setattr(run_stt_screen, "release_cached_cuda", lambda: order.append("release"))
    out = tmp_path / "o"
    argv = ["--candidate", "f", "--set", str(data), "--out", str(out), "--device", "cpu", "--latency-n", "3"]
    assert run_stt_screen.main(argv) == 0
    s = json.loads((out / "f__s.summary.json").read_text())
    assert s["vram"]["max_mib"] == 9000 and s["latency_b1"]["vram"]["max_mib"] == 5000
    assert order == ["release", "inner", "outer"]  # the batch-8 cache is released before the batch-1 peak


def test_release_cached_cuda_empties_only_a_loaded_torch(monkeypatch):
    import sys
    import types

    monkeypatch.delitem(sys.modules, "torch", raising=False)
    run_stt_screen.release_cached_cuda()  # no torch loaded: nothing to do, no import
    assert "torch" not in sys.modules
    calls = []
    cuda = types.SimpleNamespace(is_available=lambda: True, empty_cache=lambda: calls.append(1))
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    run_stt_screen.release_cached_cuda()
    assert calls == [1]

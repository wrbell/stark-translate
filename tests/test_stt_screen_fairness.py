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
        def __init__(self, **kw):
            made.append(self)
            self.result, self._baseline = {}, 0

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            order.append("exit")
            self.result = {"max_mib": 9000}

        def mark(self):
            order.append("mark")
            return len(order)

        def window(self, start, end):
            order.append("window")
            return {"max_mib": 5000, "n_samples": 12, "baseline_mib": 0, "delta_mib": 5000}

    made = []
    monkeypatch.setattr(run_stt_screen, "VramPeak", Vram)
    monkeypatch.setattr(run_stt_screen, "release_cached_cuda", lambda: order.append("release"))
    out = tmp_path / "o"
    argv = ["--candidate", "f", "--set", str(data), "--out", str(out), "--device", "cpu", "--latency-n", "3"]
    assert run_stt_screen.main(argv) == 0
    s = json.loads((out / "f__s.summary.json").read_text())
    assert len(made) == 1  # one sampler thread for the whole run
    assert s["vram"]["max_mib"] == 9000 and s["latency_b1"]["vram"]["max_mib"] == 5000
    # load window (mark, mark, window) first, then the release, then the batch-1 window
    assert order == ["mark", "mark", "window", "release", "mark", "mark", "window", "exit"]
    load = s["vram"]["load"]
    assert load["max_mib"] == 5000 and load["delta_mib"] == 5000 and load["n_samples"] == 12
    assert s["vram_schema"] == 5


def test_stt_summary_side_peak_is_the_larger_of_load_and_batch1_delta(tmp_path):
    from evals.run import stt_summary_side

    def side(b1, load):
        f = tmp_path / "s.json"
        vram = {"load": load} if load else {}
        f.write_text(json.dumps({"vram": vram, "latency_b1": {"latency_ms": {"p95": 1.0}, "vram": b1}}))
        return stt_summary_side(f)

    ok = {"delta_mib": 3000, "batch1_valid": True}
    assert side(ok, {"delta_mib": 5000})["peak_mem_mb"] == 5000  # the load needs more
    assert side(ok, {"delta_mib": 2000})["peak_mem_mb"] == 3000  # batch 1 needs more
    assert side(ok, None)["peak_mem_mb"] == 3000  # schema 4: unchanged
    assert "peak_mem_mb" not in side({"delta_mib": 3000, "batch1_valid": False}, {"delta_mib": 5000})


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


class _FakeSampler:
    def __init__(self, interval_s=1.0, n=12, peak=7000):
        self.interval_s, self._n, self._peak = interval_s, n, peak

    def start(self):
        pass

    def stop(self):
        return {"max_mib": self._peak, "n_samples": self._n}

    def mark(self):
        return 0

    def window(self, start, end=None):
        return {"max_mib": self._peak, "n_samples": self._n}


def test_vrampeak_uses_a_given_preload_baseline_and_the_same_interval():
    seen = []

    def mk(interval_s):
        seen.append(interval_s)
        return _FakeSampler(interval_s)

    with run_stt_screen.VramPeak(interval_s=0.2, sampler_cls=mk, used_fn=lambda: 3000, baseline_mib=216) as v:
        pass
    assert v.result["baseline_mib"] == 216 and v.result["delta_mib"] == 7000 - 216
    assert seen == [0.2]


_REAL_VRAMPEAK = run_stt_screen.VramPeak


def _real_vrampeak(kw, used_fn):
    return _REAL_VRAMPEAK(sampler_cls=lambda interval_s: _FakeSampler(interval_s), used_fn=used_fn, **kw)


def test_main_batch1_vram_uses_the_preload_baseline_and_is_valid(tmp_path, wavs, monkeypatch):  # noqa: F811
    data = tmp_path / "s.jsonl"
    _write_set(data, [{"id": f"r{i}", "audio": w, "ref": "x", "lang": "en"} for i, w in enumerate(wavs)])
    monkeypatch.setattr("evals.stt_candidates.get_candidate", lambda name: FakeCandidate())
    used = iter([216, 9999, 9999])  # only the first read (before the load) may set the baseline
    monkeypatch.setattr(run_stt_screen, "VramPeak", lambda **kw: _real_vrampeak(kw, lambda: next(used)))
    monkeypatch.setattr(run_stt_screen, "release_cached_cuda", lambda: 4096)
    out = tmp_path / "o"
    argv = ["--candidate", "f", "--set", str(data), "--out", str(out), "--device", "cpu", "--latency-n", "3"]
    assert run_stt_screen.main(argv) == 0
    s = json.loads((out / "f__s.summary.json").read_text())
    b1 = s["latency_b1"]["vram"]
    assert b1["baseline_mib"] == 216 and b1["delta_mib"] == 7000 - 216
    assert b1["n_samples"] == 12 and b1["batch1_valid"] is True
    assert b1["reserved_before_mib"] == 4096
    assert s["vram_schema"] == 5


def test_batch1_invalid_when_too_few_samples_or_no_preload_baseline():
    ok = {"n_samples": 12, "baseline_mib": 216}
    assert run_stt_screen.batch1_vram_valid(ok, 216) is True
    assert run_stt_screen.batch1_vram_valid({**ok, "n_samples": 3}, 216) is False
    assert run_stt_screen.batch1_vram_valid({**ok, "baseline_mib": 0}, 0) is False
    assert run_stt_screen.batch1_vram_valid({**ok, "baseline_mib": 300}, 216) is False


def test_release_cached_cuda_returns_reserved_mib(monkeypatch):
    import sys
    import types

    cuda = types.SimpleNamespace(
        is_available=lambda: True, empty_cache=lambda: None, memory_reserved=lambda: 5 * 1024 * 1024
    )
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    assert run_stt_screen.release_cached_cuda() == 5
    monkeypatch.delitem(sys.modules, "torch")
    assert run_stt_screen.release_cached_cuda() is None


def test_vrampeak_window_uses_samples_between_two_marks_and_the_run_baseline():
    class S(_FakeSampler):
        def __init__(self, interval_s=1.0):
            super().__init__(interval_s)
            self.marks = iter([5, 9])

        def mark(self):
            return next(self.marks)

        def window(self, start, end=None):
            assert (start, end) == (5, 9)
            return {"max_mib": 4200, "n_samples": 4}

    with run_stt_screen.VramPeak(interval_s=0.2, sampler_cls=S, used_fn=lambda: 300) as v:
        m0, m1 = v.mark(), v.mark()
        w = v.window(m0, m1)
    assert w == {"available": True, "max_mib": 4200, "n_samples": 4, "baseline_mib": 300, "delta_mib": 3900}
    assert run_stt_screen.batch1_vram_valid(w, 300) is False  # 4 samples: too few


def test_batch1_valid_needs_half_the_expected_samples_when_known():
    r = {"baseline_mib": 216, "expected_samples": 190}
    assert run_stt_screen.batch1_vram_valid({**r, "n_samples": 95}, 216) is True
    assert run_stt_screen.batch1_vram_valid({**r, "n_samples": 94}, 216) is False
    assert run_stt_screen.batch1_vram_valid({**r, "n_samples": 11}, 216) is False  # the parakeet-v3 case
    assert run_stt_screen.batch1_vram_valid({**r, "expected_samples": 12, "n_samples": 10}, 216) is True
    assert run_stt_screen.batch1_vram_valid({**r, "expected_samples": 0, "n_samples": 10}, 216) is True


def test_latency_pass_records_a_hash_of_the_ordered_clip_ids(wavs):  # noqa: F811
    rows = _rows(wavs)
    cand = FakeCandidate()
    cand.load("cpu", batch_size=1)
    a = run_stt_screen.run_latency_pass(cand, rows, n=6, seed=1)
    b = run_stt_screen.run_latency_pass(cand, list(rows), n=6, seed=1)
    c = run_stt_screen.run_latency_pass(cand, rows[::2], n=6, seed=1)  # another stride
    assert len(a["clip_ids_sha256"]) == 64
    assert a["clip_ids_sha256"] == b["clip_ids_sha256"]
    assert a["clip_ids_sha256"] != c["clip_ids_sha256"]

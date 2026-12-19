"""Tests for evals.endpoint_screen with synthetic word times and fake VAD probabilities. No model, no audio."""

from __future__ import annotations

import json

import numpy as np
import pytest

from evals import endpoint_screen as es

FR = 512 / 16000  # one frame, 32 ms


def probs(*runs):
    """Probability stream from (n_frames, value) runs."""
    return [v for n, v in runs for _ in range(n)]


class FakeVAD:
    """Stateful fake: a frame is speech (0.9) only if its index since the last reset is in ``speech``."""

    def __init__(self, speech):
        self.speech, self.i, self.resets, self.at = speech, 0, 0, []
        self.calls = 0

    def reset_states(self):
        self.resets += 1
        self.at.append(self.calls)
        self.i = 0

    def __call__(self, frame, sr):
        v = 0.9 if self.speech(self.i) else 0.0
        self.i += 1
        self.calls += 1
        return np.float32(v)


def run(p, threshold=0.5):
    """end_events over a plain probability stream (VAD state ignored)."""
    it = iter(p)

    class Plain(FakeVAD):
        def __call__(self, frame, sr):
            self.calls += 1
            return np.float32(next(it))

    return es.end_events(Plain(lambda i: False), np.zeros(len(p) * 512, np.float32), threshold)[0]


def test_end_events_fire_after_silence_trigger():
    # 40 speech frames (1.28 s), then 30 silent frames. max_silence_frames = int(0.5*16000/512) = 15.
    ev = run(probs((40, 0.9), (30, 0.0)))
    assert ev == [pytest.approx((40 + 15) * FR)]  # trigger on the 15th silent frame (index 54)


def test_short_buffer_is_dropped_like_live():
    # 5 speech + 14 buffered silent frames = 19 frames = 0.608 s < 0.7 s: live discards it, no end event.
    assert run(probs((5, 0.9), (40, 0.0))) == []
    # 10 + 14 = 24 frames = 0.768 s: long enough.
    assert len(run(probs((10, 0.9), (40, 0.0)))) == 1


def test_threshold_applies():
    p = probs((40, 0.4), (30, 0.0))
    assert run(p, 0.5) == []
    assert len(run(p, 0.3)) == 1


def test_vad_state_reset_at_end_discard_and_hard_cut():
    audio = np.zeros(200 * 512, np.float32)
    # speech frames 0-39 then silence: end event at frame 54 -> reset after it (plus the initial reset).
    v = FakeVAD(lambda i: i < 40)
    ev, n = es.end_events(v, audio[: 60 * 512], 0.5)
    assert len(ev) == 1 and v.at[0] == 0 and v.at[1] == 55  # initial reset, then right after frame 54
    # after the reset the fake sees speech again, so a second and third utterance end every 55 frames
    assert len(es.end_events(FakeVAD(lambda i: i < 40), audio, 0.5)[0]) == 3
    # short discard: 5 speech frames then silence -> discard resets (no event)
    v = FakeVAD(lambda i: i < 5)
    ev, n = es.end_events(v, np.zeros(24 * 512, np.float32), 0.5)
    assert ev == [] and n["short_discards"] == 1 and v.at[1] == 20  # reset after silence frame 19 (5 + 15)
    # continuous speech: hard force cut at 8 s = 250 frames, no silence boundary -> reset
    v = FakeVAD(lambda i: True)
    ev, n = es.end_events(v, np.zeros(260 * 512, np.float32), 0.5)
    assert ev == [pytest.approx(250 * FR)] and n["force_cuts"] == 1 and v.at[1] == 250


def test_smart_force_cut_keeps_vad_state():
    # speech, 3 silent frames (boundary at frame 40), speech again to 8 s: smart cut, no reset.
    v = FakeVAD(lambda i: not 40 <= i < 43)
    ev, n = es.end_events(v, np.zeros(260 * 512, np.float32), 0.5)
    assert n["force_cuts"] == 1 and ev == [pytest.approx(250 * FR)] and v.resets == 1  # only the initial reset


def test_score_delay_missed_and_spurious():
    words = [(0.0, 1.0), (2.0, 3.0), (3.2, 4.0), (5.0, 6.0)]
    # gaps: 1.0 (pause), 0.2 (short), 1.0 (pause)
    events = [1.5, 2.5, 3.1, 3.3, 5.7]
    # 1.5 -> pause 1 (delay 0.5); 2.5 inside word 2 (spurious); 3.1 inside word 2? no, word 2 ends 3.0
    # so 3.1 is in the short gap (spurious); 3.3 inside word 3 (spurious); 5.7 inside word 4 (spurious).
    # pause 3 (4.0 -> 5.0) has no event: missed.
    r = es.score(words, events, min_silence=0.5)
    assert r["delays"] == [pytest.approx(0.5)]
    assert r["pauses"] == 2
    assert r["missed"] == 1
    assert r["spurious"] == 4
    assert r["extra"] == 0
    assert r["minutes"] == pytest.approx(6.0 / 60)


def test_score_extra_events_and_event_after_next_word_is_missed():
    words = [(0.0, 1.0), (2.0, 3.0)]
    r = es.score(words, [1.5, 1.8, 3.5], min_silence=0.5)
    assert r["delays"] == [pytest.approx(0.5)]
    assert r["extra"] == 2  # second event in the same gap, and one after the last word
    assert r["spurious"] == 0
    r2 = es.score(words, [2.2], min_silence=0.5)  # fires after the next word started
    assert r2["missed"] == 1 and r2["spurious"] == 1


def test_score_splits_early_ends_from_delay():
    words = [(0.0, 1.0), (3.0, 4.0), (6.0, 7.0)]
    # window = 15 frames = 0.48 s; tolerance one frame: delay counts from 0.448 s.
    r = es.score(words, [1.30, 4.5, 4.55, 9.0], min_silence=0.5)
    assert r["delays_all"] == [pytest.approx(0.30), pytest.approx(0.5)]  # 1.30 early, 4.5 on time
    assert r["delays"] == [pytest.approx(0.5)]
    assert r["early_end"] == 1
    assert r["extra"] == 2  # second event in gap 2, and 9.0 after the last word
    a = es.aggregate([r])
    assert a["early_end_rate"] == pytest.approx(0.5) and a["delay_all_p50"] == pytest.approx(0.4)
    assert es.per_sermon_values(r)["extra_per_min"] == pytest.approx(2 / (7 / 60))
    assert es.per_sermon_values(r)["early_end_rate"] == pytest.approx(0.5)


def test_percentile_and_aggregate():
    rows = [
        {
            "delays": [0.5, 0.6],
            "delays_all": [0.5, 0.6],
            "early_end": 0,
            "pauses": 3,
            "missed": 1,
            "spurious": 2,
            "extra": 0,
            "minutes": 1.0,
        },
        {
            "delays": [0.7],
            "delays_all": [0.7],
            "early_end": 0,
            "pauses": 1,
            "missed": 0,
            "spurious": 0,
            "extra": 0,
            "minutes": 1.0,
        },
    ]
    a = es.aggregate(rows)
    assert a["pauses"] == 4 and a["missed_rate"] == pytest.approx(0.25)
    assert a["spurious_per_min"] == pytest.approx(1.0)
    assert a["delay_p50"] == pytest.approx(0.6)


def test_select_sermons_refuses_test_split():
    reg = {"sermons": [{"id": "a", "split": "dev"}, {"id": "b", "split": "test"}, {"id": "c", "split": "train"}]}
    assert es.select_sermons(reg, None, 10) == ["a"]
    with pytest.raises(SystemExit, match="not dev"):
        es.select_sermons(reg, ["a", "b"], 10)


def test_parse_arm():
    assert es.parse_arm("v63=silero-vad-onnx-6.3:0.45") == ("v63", "silero-vad-onnx-6.3", 0.45)
    with pytest.raises(SystemExit):
        es.parse_arm("nothreshold=key")


def test_refuses_to_overwrite(tmp_path):
    (tmp_path / "report.json").write_text("{}")
    with pytest.raises(SystemExit, match="exists"):
        es.check_out(tmp_path)
    es.check_out(tmp_path / "fresh")  # missing dir is fine


def test_compare_pairs_by_sermon():
    a = {
        "s1": {
            "delay_mean": 0.6,
            "missed_rate": 0.1,
            "spurious_per_min": 1.0,
            "extra_per_min": 1.0,
            "early_end_rate": 0.1,
        },
        "s2": {
            "delay_mean": 0.8,
            "missed_rate": 0.2,
            "spurious_per_min": 2.0,
            "extra_per_min": 2.0,
            "early_end_rate": 0.2,
        },
    }
    b = {
        "s1": {
            "delay_mean": 0.5,
            "missed_rate": 0.1,
            "spurious_per_min": 0.5,
            "extra_per_min": 0.5,
            "early_end_rate": 0.0,
        },
        "s2": {
            "delay_mean": 0.6,
            "missed_rate": 0.0,
            "spurious_per_min": 1.0,
            "extra_per_min": 1.0,
            "early_end_rate": 0.1,
        },
    }
    d = es.compare(a, b, resamples=200)
    assert d["n_sermons"] == 2
    assert d["delay_mean"]["delta"] == pytest.approx(-0.15)  # b - a
    json.dumps(d)

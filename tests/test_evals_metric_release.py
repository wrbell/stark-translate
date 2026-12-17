"""score_all frees each metric model it built before it loads the next one. No model loads."""

from __future__ import annotations

from types import SimpleNamespace

from evals import metrics_mt, run


class FakeScorer(metrics_mt.Scorer):
    def __init__(self, name, log):
        self.name, self.log, self._model = name, log, object()

    def score(self, src, hyp, refs):
        self.log.append(("score", self.name, self._model is not None))
        return [0.0] * len(hyp)


def test_score_all_releases_each_built_scorer_before_the_next(monkeypatch):
    log = []
    monkeypatch.setattr(metrics_mt, "build_scorer", lambda name, device: FakeScorer(name, log))
    orig = metrics_mt.Scorer.close

    def spy(self):
        log.append(("close", self.name))
        orig(self)

    monkeypatch.setattr(metrics_mt.Scorer, "close", spy)
    seg = SimpleNamespace(src="a", refs=["b"], lang_pair="en-es")
    pairing = SimpleNamespace(segments=[seg], hyps=["c"])
    run.score_all("mt", ["xcomet-xl", "cometkiwi"], pairing)
    assert log == [
        ("score", "xcomet-xl", True),
        ("close", "xcomet-xl"),
        ("score", "cometkiwi", True),
        ("close", "cometkiwi"),
    ]


def test_close_drops_the_model_and_is_safe_twice():
    sc = metrics_mt.CometScorer("comet22", "Unbabel/wmt22-comet-da", qe=False)
    sc._model = object()
    sc.close()
    sc.close()
    assert sc._model is None


def test_injected_scorers_are_not_closed(monkeypatch):
    log = []
    fake = FakeScorer("chrf", log)
    monkeypatch.setattr(metrics_mt.Scorer, "close", lambda self: log.append(("close", self.name)))
    seg = SimpleNamespace(src="a", refs=["b"], lang_pair="en-es")
    run.score_all("mt", ["chrf"], SimpleNamespace(segments=[seg], hyps=["c"]), scorers={"chrf": fake})
    assert ("close", "chrf") not in log

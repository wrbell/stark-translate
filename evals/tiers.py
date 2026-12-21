"""Tier configs. Override any tier with `--tier-config file.yaml` (same keys)."""

from stark_translate.profiles import TIER_BUDGETS

TIERS: dict[str, dict] = {
    # Smoke: cheap checks, at most 5 min on the A2000 for the standard smoke set.
    "smoke": {
        "mt_metrics": ["chrf", "bleu", "metricx-large-ref", "metricx-large-qe"],
        "stt_metrics": ["wer", "raw_wer"],
        "max_segments": 400,
        "resamples": 1000,
        "require_term_suite": False,
        "term_subset": "smoke",  # the 150-item smoke subset of the term set
        "term_exclude_splits": ["test"],  # term splits left out of the score; only release scores test
        "require_judge": False,
        "judge_mode": None,
        "judge_n": 0,
    },
    # Screen: the full metric set for choosing between candidates.
    "screen": {
        "mt_metrics": ["chrf", "bleu", "comet22", "xcomet-xl", "cometkiwi", "metricx-xl-ref", "metricx-xl-qe"],
        "stt_metrics": ["wer", "raw_wer"],
        "max_segments": None,
        "resamples": 2000,
        "require_term_suite": True,
        "term_subset": "full",
        "term_exclude_splits": ["test"],
        "require_judge": True,
        "judge_tasks": ["mt"],  # STT screens have no judge
        "judge_mode": "pairwise",  # blinded A/B, both orders; Gemini and terra families split the segments
        "judge_n": 200,
    },
    # Release: screen plus a judge verdict, more resamples. A default may change only here.
    "release": {
        "mt_metrics": ["chrf", "bleu", "comet22", "xcomet-xl", "cometkiwi", "metricx-xl-ref", "metricx-xl-qe"],
        "stt_metrics": ["wer", "raw_wer"],
        "max_segments": None,
        "resamples": 10000,
        "require_term_suite": True,
        "term_subset": "full",
        "term_exclude_splits": [],  # release scores the test split too
        "require_judge": True,
        "judge_mode": "mqm",  # error spans; Gemini and terra families split the segments
        "judge_modes": ["pairwise", "mqm"],  # DESIGN: the screen's pairwise verdict AND the MQM verdict
        "require_input_hashes": True,  # the verdict must carry the sha256 of what it judged
        "judge_n": 300,
        "judge_n_pairwise": 200,
    },
}


# Hardware tiers (`--hw-tier`): the gate checks the arm against the budget of the tier it must fit.
# VRAM comes from the profile ceilings in stark_translate/profiles.py. Latency p95 has no agreed number:
# None means report-only (DESIGN addendum 2026-12-18, tier budgets).
DEFAULT_HW_TIER = "heavy"  # the 16 GB A2000 we run on


def hw_budgets(hw_tier: str) -> dict:
    """Gate budgets of a hardware tier: keys match `gate.evaluate` (`peak_mem_mb`, `latency_p95_ms`)."""
    gb = TIER_BUDGETS[hw_tier].min_vram_gb
    return {"peak_mem_mb": gb * 1024 if gb else None, "latency_p95_ms": None}

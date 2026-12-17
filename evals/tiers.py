"""Tier configs. Override any tier with `--tier-config file.yaml` (same keys)."""

TIERS: dict[str, dict] = {
    # Smoke: cheap checks, at most 5 min on the A2000 for the standard smoke set.
    "smoke": {
        "mt_metrics": ["chrf", "bleu", "metricx-large-ref", "metricx-large-qe"],
        "stt_metrics": ["wer", "raw_wer"],
        "max_segments": 400,
        "resamples": 1000,
        "require_term_suite": False,
        "term_subset": "smoke",  # the 150-item smoke subset of the term set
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
        "require_judge": True,
        "judge_mode": "mqm",  # error spans; Gemini and terra families split the segments
        "judge_n": 300,
    },
}

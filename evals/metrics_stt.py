"""STT metrics: normalized WER, raw WER, glossary and name recall, per-sermon WER.

The normalized WER needs the `whisper_normalizer` package. There is no regex
fallback: a missing package raises, so a silent change of the metric is impossible.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence


def get_normalizer(lang: str = "en") -> Callable[[str], str]:
    try:
        if lang == "en":
            from whisper_normalizer.english import EnglishTextNormalizer

            return EnglishTextNormalizer()
        from whisper_normalizer.basic import BasicTextNormalizer

        return BasicTextNormalizer()
    except ImportError as exc:
        raise RuntimeError(
            "whisper_normalizer is required for normalized WER (pip install whisper-normalizer). There is no fallback."
        ) from exc


def edit_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    """Word-level Levenshtein distance."""
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def segment_errors(ref: str, hyp: str, normalizer: Callable[[str], str] | None = None) -> tuple[int, int]:
    """(word errors, reference words). `normalizer=None` is raw WER: case and punctuation kept."""
    if normalizer is not None:
        ref, hyp = normalizer(ref), normalizer(hyp)
    r, h = ref.split(), hyp.split()
    return edit_distance(r, h), len(r)


def wer(refs: Sequence[str], hyps: Sequence[str], normalizer: Callable[[str], str] | None = None) -> float:
    """Corpus WER: total errors over total reference words."""
    errs = words = 0
    for ref, hyp in zip(refs, hyps, strict=True):
        e, w = segment_errors(ref, hyp, normalizer)
        errs, words = errs + e, words + w
    return errs / words if words else 0.0


def per_segment_wer(refs, hyps, normalizer=None) -> list[float]:
    out = []
    for ref, hyp in zip(refs, hyps, strict=True):
        e, w = segment_errors(ref, hyp, normalizer)
        out.append(e / w if w else (0.0 if e == 0 else 1.0))
    return out


def per_group_wer(groups: Sequence[str], refs, hyps, normalizer=None) -> dict[str, float]:
    """Corpus WER per group (per sermon)."""
    acc: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for g, ref, hyp in zip(groups, refs, hyps, strict=True):
        e, w = segment_errors(ref, hyp, normalizer)
        acc[g][0] += e
        acc[g][1] += w
    return {g: (e / w if w else 0.0) for g, (e, w) in sorted(acc.items())}


def _count(term: str, text: str) -> int:
    pattern = r"(?<!\w)" + re.escape(term.lower()) + r"(?!\w)"
    return len(re.findall(pattern, text.lower()))


def term_recall(refs: Sequence[str], hyps: Sequence[str], terms: Sequence[str]) -> dict:
    """Recall of listed terms (glossary or names).

    For each term, the expected count is its count in the reference; the hit
    count is min(reference count, hypothesis count). Terms absent from every
    reference are ignored. Matching is case-insensitive on whole words, on the
    text as given (normalize first if needed).
    """
    expected: Counter = Counter()
    hit: Counter = Counter()
    for ref, hyp in zip(refs, hyps, strict=True):
        for t in terms:
            c = _count(t, ref)
            if c:
                expected[t] += c
                hit[t] += min(c, _count(t, hyp))
    total = sum(expected.values())
    return {
        "recall": (sum(hit.values()) / total) if total else None,
        "expected": total,
        "per_term": {t: hit[t] / expected[t] for t in expected},
    }


# -- glossary-term recall (tier2 glossary) ------------------------------------------------


def clip_term_hits(ref: str, hyp: str, lang: str, table: dict) -> dict[str, tuple[int, int]]:
    """Per class: (reference count, hits) of the glossary terms in one clip. Empty when the reference has none.

    A term is its English key (lang "en") or its glossary Spanish form `default_es` (lang "es"): STT does not
    translate, so the accepted translation variants do not count. Matching is on lemma forms
    (`evals.terms.lemma_forms`: case, accents and plural/-ed/-ing folded), the same on both sides. The hits of
    a term are min(reference count, hypothesis count), as in `term_recall`.
    """
    from evals import terms

    ref_forms, hyp_forms = terms.lemma_forms(ref, lang), terms.lemma_forms(hyp, lang)
    out: dict[str, list[int]] = {}
    for key, entry in table["terms"].items():
        surface = key if lang == "en" else entry.get("default_es")
        if not surface:
            continue
        n_ref = len({sp[0] for sp in terms.find_variant(surface, ref_forms, lang, terms.lemma_forms)})
        if not n_ref:
            continue
        n_hyp = len({sp[0] for sp in terms.find_variant(surface, hyp_forms, lang, terms.lemma_forms)})
        acc = out.setdefault(entry.get("cls", "other"), [0, 0])
        acc[0] += n_ref
        acc[1] += min(n_ref, n_hyp)
    return {c: (e, h) for c, (e, h) in out.items()}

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


def _term_spans(forms, surfaces_by_term: dict[str, list[str]], lang: str) -> dict[str, int]:
    """Count, per term, the non-overlapping spans of `forms` matched by any of its surfaces.

    All (term, span) candidates are collected. Spans are then taken longest first (ties: earliest start). A span
    that overlaps one already taken is dropped, so one stretch of text is credited to the longest match only
    ("First Epistle to the Corinthians" does not also count "Corinthians" or "epistle"). Terms that match the
    exact same span (shared surfaces, such as "gospel" and "good news") all get credit for it.
    """
    from evals import terms

    by_span: dict[tuple[int, int], list[str]] = {}
    for term, surfaces in surfaces_by_term.items():
        for surface in surfaces:
            for span in terms.find_variant(surface, forms, lang, terms.lemma_forms):
                owners = by_span.setdefault(span, [])
                if term not in owners:
                    owners.append(term)
    taken: list[tuple[int, int]] = []
    counts: dict[str, int] = {}
    for span in sorted(by_span, key=lambda sp: (sp[0] - sp[1], sp[0])):
        if any(span[0] < t[1] and t[0] < span[1] for t in taken):
            continue
        taken.append(span)
        for term in by_span[span]:
            counts[term] = counts.get(term, 0) + 1
    return counts


def clip_term_hits(ref: str, hyp: str, lang: str, table: dict) -> dict[str, tuple[int, int]]:
    """Per class: (reference count, hits) of the glossary terms in one clip. Empty when the reference has none.

    The surfaces of a term are its English key plus `en_accepted` (lang "en"), or `default_es` plus `es_accepted`
    (lang "es"), de-duplicated, empty ones skipped. A surface listed in `*_forbidden` of the same term never
    counts. So "first Peter" is a hit for "1 Peter". Matching is on lemma forms (`evals.terms.lemma_forms`: case,
    accents and plural/-ed/-ing folded), the same on both sides. The occurrences of a term on one side are its
    non-overlapping spans (`_term_spans`: the longest match wins a stretch of text, across terms). The hits of a
    term are min(reference count, hypothesis count), as in `term_recall`.
    """
    from evals import terms

    surfaces_by_term: dict[str, list[str]] = {}
    for key, entry in table["terms"].items():
        if lang == "en":
            raw = [key, *entry.get("en_accepted", [])]
            forbidden = {f.lower() for f in entry.get("en_forbidden", [])}
        else:
            raw = [entry.get("default_es"), *entry.get("es_accepted", [])]
            forbidden = {f.lower() for f in entry.get("es_forbidden", [])}
        seen: list[str] = []
        for surface in raw:
            if surface and surface.lower() not in forbidden and surface.lower() not in {x.lower() for x in seen}:
                seen.append(surface)
        if seen:
            surfaces_by_term[key] = seen
    ref_counts = _term_spans(terms.lemma_forms(ref, lang), surfaces_by_term, lang)
    if not ref_counts:
        return {}
    hyp_counts = _term_spans(terms.lemma_forms(hyp, lang), surfaces_by_term, lang)
    out: dict[str, list[int]] = {}
    for key, n_ref in ref_counts.items():
        acc = out.setdefault(table["terms"][key].get("cls", "other"), [0, 0])
        acc[0] += n_ref
        acc[1] += min(n_ref, hyp_counts.get(key, 0))
    return {c: (e, h) for c, (e, h) in out.items()}

"""STT metrics: normalized WER, raw WER, glossary and name recall, per-sermon WER.

The normalized WER needs the `whisper_normalizer` package. There is no regex
fallback: a missing package raises, so a silent change of the metric is impossible.
"""

from __future__ import annotations

import re
import unicodedata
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


_ORDINALS = {
    "first": "1", "1st": "1", "primera": "1", "primero": "1", "primer": "1", "1a": "1", "1o": "1",
    "second": "2", "2nd": "2", "segunda": "2", "segundo": "2", "2a": "2", "2o": "2",
    "third": "3", "3rd": "3", "tercera": "3", "tercero": "3", "tercer": "3", "3a": "3", "3o": "3",
}  # fmt: skip


def _orthographic_form(text: str) -> str:
    """Normalize `text` so that spelling variants of a numbered name compare equal.

    Lower-case, fold accents (NFKD also turns the ordinal signs ª and º into a and o), and map ordinal forms to
    digits: first/1st/primera/1.ª become 1, and so on up to 3. A "de" right after an ordinal is dropped, so
    "Primera de Corintios" equals "1 Corintios". Other words are kept: this is not a translation.
    """
    folded = "".join(c for c in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(c))
    folded = re.sub(r"\b([123])\s*\.\s*(?=[ao]\b)", r"\1", folded)  # "1.a" -> "1a"
    out: list[str] = []
    after_ordinal = False
    for tok in re.findall(r"\w+", folded):
        digit = _ORDINALS.get(tok)
        if digit:
            out.append(digit)
            after_ordinal = True
            continue
        if not (after_ordinal and tok == "de"):
            out.append(tok)
        after_ordinal = False
    return " ".join(out)


def _surfaces(key: str, entry: dict, lang: str) -> list[str]:
    """The surfaces of one term: its key (en) or `default_es` (es), plus orthographic variants only.

    `*_accepted` lists hold translation alternatives for MT ("faith" -> "belief"). STT does not translate, so only
    a variant that equals the key after `_orthographic_form` counts. `*_forbidden` entries never count.
    """
    base = key if lang == "en" else entry.get("default_es")
    if not base:
        return []
    forbidden = {f.lower() for f in entry.get(f"{lang}_forbidden", [])}
    target = _orthographic_form(base)
    out = [base]
    for variant in entry.get(f"{lang}_accepted", []):
        if (
            variant
            and variant.lower() not in forbidden
            and variant not in out
            and _orthographic_form(variant) == target
        ):
            out.append(variant)
    return out


def clip_term_hits(ref: str, hyp: str, lang: str, table: dict) -> dict[str, tuple[int, int]]:
    """Per class: (reference count, hits) of the glossary terms in one clip. Empty when the reference has none.

    A term is its English key (lang "en") or its glossary Spanish form `default_es` (lang "es"), plus its
    orthographic variants (`_surfaces`: "first Peter" for "1 Peter"). STT does not translate, so translation
    alternatives do not count. Each term is counted on its own: terms do not compete for text. Matching is on
    lemma forms (`evals.terms.lemma_forms`: case, accents and plural/-ed/-ing folded), the same on both sides.
    The occurrences of a term are its distinct match starts; the hits are min(reference count, hypothesis
    count), as in `term_recall`.
    """
    from evals import terms

    ref_forms, hyp_forms = terms.lemma_forms(ref, lang), terms.lemma_forms(hyp, lang)

    def starts(surfaces: list[str], forms) -> int:
        return len({sp[0] for s in surfaces for sp in terms.find_variant(s, forms, lang, terms.lemma_forms)})

    out: dict[str, list[int]] = {}
    for key, entry in table["terms"].items():
        surfaces = _surfaces(key, entry, lang)
        n_ref = starts(surfaces, ref_forms) if surfaces else 0
        if not n_ref:
            continue
        acc = out.setdefault(entry.get("cls", "other"), [0, 0])
        acc[0] += n_ref
        acc[1] += min(n_ref, starts(surfaces, hyp_forms))
    return {c: (e, h) for c, (e, h) in out.items()}

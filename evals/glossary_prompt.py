"""Glossary few-shot block for the MT prompt: only the glossary entries found in one sentence.

The glossary is `bible_data/glossary/tier2_master.json` (English key, Spanish rendering). Detection reuses
`evals.build_mt_sets.Tagger`, with its stoplist of common words (`COMMON_TERMS`). The block also holds a few
fixed examples that show the assembly sense and the secular sense. The examples were written by hand from
general church usage. They are not taken from any eval set or term suite.
The module loads no model. `build_prompt_block` returns "" when the sentence has no glossary term.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path

from evals.build_mt_sets import COMMON_TERMS, GLOSSARY_REL, Tagger

ROOT = Path(__file__).resolve().parent.parent
VARIANTS = ("base", "glossary")

# (English, Spanish) pairs. Direction es-en uses them the other way round.
EXAMPLES: tuple[tuple[str, str], ...] = (
    (
        "We gather on the first day of the week for the breaking of bread.",
        "Nos reunimos el primer día de la semana para el partimiento del pan.",
    ),
    (
        "The choir sang a gospel song at the school concert.",
        "El coro cantó una canción de gospel en el concierto de la escuela.",
    ),
    (
        "She won a fellowship to study chemistry at the university.",
        "Ganó una beca para estudiar química en la universidad.",
    ),
    (
        "The bank added a covenant to the mortgage contract.",
        "El banco añadió una cláusula al contrato de la hipoteca.",
    ),
)


@functools.cache
def _taggers() -> dict[str, Tagger]:
    glossary = json.loads((ROOT / GLOSSARY_REL).read_text(encoding="utf-8"))
    reverse: dict[str, str] = {}
    for en, es in glossary.items():
        if "(" not in en:  # names too; a sense note such as "James (the apostle)" has no single reverse
            reverse.setdefault(es, en)
    return {"en": Tagger(glossary), "es": Tagger(reverse)}


def glossary_hints(src: str, direction: str) -> list[tuple[str, str]]:
    """Return (source term, target rendering) for each glossary term or name in `src`, in order, no repeats."""
    lang = direction.split("-")[0]
    if lang not in ("en", "es"):
        raise ValueError(f"direction must be en-es or es-en, not {direction!r}")
    tagger = _taggers()[lang]
    out: list[tuple[str, str]] = []
    # glossary_for: terms and capitalized names (Lord's Supper, Holy Spirit, books); James gives both senses
    for term, target in tagger.glossary_for(src).items():
        english = term if lang == "en" else target
        if english.lower() not in COMMON_TERMS:
            out.append((term, target))
    return out


def build_prompt_block(src: str, direction: str) -> str:
    """Return the notes block for one sentence, or "" when it has no glossary term."""
    hints = glossary_hints(src, direction)
    if not hints:
        return ""
    swap = direction == "es-en"
    lines = ["When a term below has its church sense in the text, use this rendering; keep a secular sense as it is:"]
    lines += [f"- {a} = {b}" for a, b in hints]
    lines.append("Examples of correct use:")
    for en, es in EXAMPLES:
        a, b = (es, en) if swap else (en, es)
        lines.append(f"{a} => {b}")
    lines.append("These notes are not part of the text. Do not translate them.")
    return "\n".join(lines)

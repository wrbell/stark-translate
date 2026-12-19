"""mwer resegmentation of an ASR word stream onto reference segments.

This is the DESIGN section 5 (Cascade) aligner. It follows the IWSLT
protocol: the hypothesis of a long-form run is split into one piece per
gold reference segment, so that the total word edit distance is minimal
(Matusov et al. 2005, "Evaluating machine translation output with
automatic sentence segmentation", IWSLT). It is a re-implementation in
pure Python. It is not the original mwerSegmenter binary.

Method: one Levenshtein DP of the concatenated references against the
hypothesis. A reference boundary may sit at any hypothesis position on
the optimal path, so the sum of the piece distances equals the global
edit distance. The path is backtracked and cut at each boundary row.

Cost: O(R x H) time (R reference words, H hypothesis words) and O(R x H)
bytes of back-pointers (one byte per cell, about 36 MB for 6,000 x
6,000), plus O(H) for the two cost rows. Pure Python: about 1 us x R x H.
"""

from __future__ import annotations


def _norm_token(tok: str) -> str:
    tok = tok.lower().replace("\u2019", "'")
    kept = "".join(c for c in tok if c.isalnum() or c == "'")
    return kept.strip("'")


def normalize(text: str) -> list[str]:
    """Lower-case, drop punctuation (keep inner apostrophes), split on spaces."""
    return [t for t in map(_norm_token, text.split()) if t]


def resegment(hyp_words: list[str], ref_segments: list[list[str]]) -> list[list[str]]:
    """Split hyp_words into len(ref_segments) contiguous pieces, minimal total edit.

    An empty-string hypothesis word is free to skip (insertion cost 0).
    Ties prefer substitution/match, then deletion, then insertion; extra
    hypothesis words at a boundary go to the following piece.
    """
    n = len(hyp_words)
    ref = [w for seg in ref_segments for w in seg]
    total = len(ref)
    ins = [0 if w == "" else 1 for w in hyp_words]
    cur = [0] * (n + 1)
    for j in range(1, n + 1):
        cur[j] = cur[j - 1] + ins[j - 1]
    back: list[bytearray] = [bytearray([2]) * (n + 1)]
    back[0][0] = 0
    for i in range(1, total + 1):
        prev = cur
        cur = [prev[0] + 1] + [0] * n
        r = ref[i - 1]
        tb = bytearray(n + 1)
        tb[0] = 1
        left = cur[0]
        for j in range(1, n + 1):
            d = prev[j - 1] + (r != hyp_words[j - 1])
            u = prev[j] + 1
            v = left + ins[j - 1]
            if d <= u and d <= v:
                left, tb[j] = d, 0
            elif u <= v:
                left, tb[j] = u, 1
            else:
                left, tb[j] = v, 2
            cur[j] = left
        back.append(tb)
    ends = []
    acc = 0
    for seg in ref_segments:
        acc += len(seg)
        ends.append(acc)
    cut = {total: n}
    i, j = total, n
    while i > 0 or j > 0:
        cut[i] = j  # overwritten while walking up: keeps the smallest j
        step = back[i][j]
        if step == 0:
            i, j = i - 1, j - 1
        elif step == 1:
            i -= 1
        else:
            j -= 1
    cut[0] = 0
    cut[total] = n
    bounds = [0] + [cut[e] for e in ends]
    return [hyp_words[bounds[k] : bounds[k + 1]] for k in range(len(ref_segments))]


def align_rows(hyp_text: str, rows: list[dict], field: str = "src") -> list[dict]:
    """Return copies of the ordered gold rows with "src_asr" set per row.

    The DP runs on normalised tokens. Each raw whitespace token is
    normalised on its own, so raw and normalised indices correspond. A
    token that normalises to empty is kept as "" (free to skip) and goes
    to the output with its raw text. Other fields are not changed.
    """
    raw = hyp_text.split()
    norm = [_norm_token(t) for t in raw]
    refs = [normalize(str(r.get(field, ""))) for r in rows]
    pieces = resegment(norm, refs)
    # map piece lengths back onto the raw tokens (same indices)
    out, pos = [], 0
    for row, piece in zip(rows, pieces, strict=True):
        new = dict(row)
        new["src_asr"] = " ".join(raw[pos : pos + len(piece)])
        pos += len(piece)
        out.append(new)
    return out

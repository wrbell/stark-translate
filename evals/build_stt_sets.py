"""Build the Eval v2 STT sets: `stt_en/test`, `stt_en/test_fresh`, `stt_es`, and the smoke subset.

Large files go under ``$STARK_EVAL_DATA``. Only small registries are committed.
No STT model is loaded. LLM judges (hydrogen, neon) hear the audio through
``evals.llm`` (agy). Deepgram is never called.

Row format (JSONL, `evals.schema` compatible; extra fields are allowed):
    id, stratum, src (audio path), refs [reference], lang_pair, group,
    lang, ref_type ("gold" | "silver"), ref_source, duration, start, end,
    and for silver rows: confidence, drafts, agreement_wer, adjudicated.

Sub-commands: see ``main``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import subprocess  # nosec B404
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from evals import llm
from evals.metrics_stt import get_normalizer, segment_errors
from evals.splits import (
    PROJECT_ROOT,
    fresh_eval_rows,
    fresh_eval_transcripts_dir,
    resolve_data,
    sha256_file,
    video_id_from_name,
)

SR = 16000
REGISTRY = PROJECT_ROOT / "evals" / "registry" / "sets.json"
FRESH_RAW = Path(os.environ.get("STARK_FRESH_RAW", "/mnt/d/Data/stt-data/stark_data/raw/fresh_2026h2"))
AFTER_DATE = "2026-03-29"
AGREE_WER = 0.10  # above this, hydrogen (High) adjudicates


def eval_root() -> Path:
    return Path(os.environ.get("STARK_EVAL_DATA", "/mnt/e/data/eval_v2"))


# ---------------------------------------------------------------------------
# Audio: read, write, silence-based chunking
# ---------------------------------------------------------------------------


def read_wav(path: Path):
    """Return (int16 mono samples as numpy array, sample rate). Plain PCM WAV only (stdlib reader)."""
    import wave

    import numpy as np

    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"{path}: need 16-bit PCM")
        ch, sr = w.getnchannels(), w.getframerate()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    return (data.reshape(-1, ch)[:, 0] if ch > 1 else data).copy(), sr


def write_wav(path: Path, samples, sr: int = SR) -> None:
    import wave

    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.asarray(samples, dtype="<i2").tobytes())


@dataclass(frozen=True)
class Span:
    start: float  # seconds
    end: float
    speech_ratio: float
    hard_cut: bool = False

    @property
    def duration(self) -> float:
        return self.end - self.start


def frame_db(samples, sr: int = SR, frame_s: float = 0.02):
    """RMS level per frame in dB (relative, int16 scale)."""
    import numpy as np

    n = int(sr * frame_s)
    count = len(samples) // n
    if count == 0:
        return np.zeros(0)
    x = samples[: count * n].astype(np.float32).reshape(count, n)
    rms = np.sqrt((x * x).mean(axis=1) + 1e-6)
    return 20.0 * np.log10(rms)


def voiced_mask(db, margin: float = 0.25):
    """Frames above a threshold between the noise floor (p5) and the speech level (p95)."""
    import numpy as np

    if len(db) == 0:
        return np.zeros(0, dtype=bool)
    lo, hi = np.percentile(db, 5), np.percentile(db, 95)
    if hi - lo < 10.0:  # no contrast: a constant level is speech or noise, not both
        return np.full(len(db), hi > 20.0, dtype=bool)
    return db > lo + margin * (hi - lo)


def silence_runs(voiced, frame_s: float = 0.02, min_s: float = 0.25) -> list[tuple[float, float]]:
    """(start, end) seconds of silent runs of at least ``min_s``."""
    runs, i, n = [], 0, len(voiced)
    while i < n:
        if voiced[i]:
            i += 1
            continue
        j = i
        while j < n and not voiced[j]:
            j += 1
        if (j - i) * frame_s >= min_s:
            runs.append((i * frame_s, j * frame_s))
        i = j
    return runs


def soft_cut(db, pos: float, min_len: float, max_len: float, frame_s: float = 0.02) -> float:
    """Cut time at the quietest 0.1 s inside [pos+min_len, pos+max_len] (singing has no real pause).

    Ties go to the later frame, so a constant signal cuts at ``pos + max_len``.
    """
    import numpy as np

    k = 5
    a, b = int((pos + min_len) / frame_s), min(int((pos + max_len) / frame_s), len(db))
    if b - a <= k:
        return round(pos + max_len, 2)
    smooth = np.convolve(db[a:b], np.ones(k) / k, mode="valid")
    j = len(smooth) - 1 - int(np.argmin(smooth[::-1]))
    return round((a + j + k / 2) * frame_s, 2)


def plan_chunks(
    samples,
    sr: int = SR,
    *,
    min_len: float = 10.0,
    target_min: float = 20.0,
    max_len: float = 30.0,
    min_speech_ratio: float = 0.3,
    min_keep: float = 3.0,
) -> list[Span]:
    """Cut a long recording into chunks of about 20-30 s, on the longest silence.

    A cut sits in the middle of a silent run. If no run lies in [target_min, max_len],
    the longest run in [min_len, max_len] is used; else a hard cut at max_len.
    Chunks with little speech (music, silence) or shorter than ``min_keep`` are dropped.
    """
    frame_s = 0.02
    db = frame_db(samples, sr, frame_s)
    voiced = voiced_mask(db)
    total = len(samples) / sr
    runs = silence_runs(voiced, frame_s)
    spans: list[Span] = []
    pos = 0.0
    while pos < total - 1e-6:
        if total - pos <= max_len:
            end, hard = total, False
        else:
            cands = [(b - a, (a + b) / 2) for a, b in runs if pos + target_min <= (a + b) / 2 <= pos + max_len]
            if not cands:
                cands = [(b - a, (a + b) / 2) for a, b in runs if pos + min_len <= (a + b) / 2 <= pos + max_len]
            if cands:
                end, hard = max(cands)[1], False
            else:
                end, hard = soft_cut(db, pos, min_len, max_len, frame_s), True
        f0, f1 = int(pos / frame_s), max(int(end / frame_s), int(pos / frame_s) + 1)
        seg = voiced[f0:f1]
        ratio = float(seg.mean()) if len(seg) else 0.0
        if end - pos >= min_keep and ratio >= min_speech_ratio:
            spans.append(Span(round(pos, 2), round(end, 2), round(ratio, 3), hard))
        pos = end
    return spans


def cut_samples(samples, start: float, end: float, sr: int = SR):
    return samples[int(start * sr) : int(end * sr)]


# ---------------------------------------------------------------------------
# Sermon selection, download, registry
# ---------------------------------------------------------------------------

_TITLE_DATE = re.compile(r"\((\d{1,2})/(\d{1,2})/(\d{2})\)")


def title_date(title: str) -> str | None:
    m = _TITLE_DATE.search(title or "")
    if not m:
        return None
    return f"20{m[3]}-{int(m[1]):02d}-{int(m[2]):02d}"


def select_new_sermons(
    entries: Sequence[dict],
    known: set[str],
    *,
    after: str = AFTER_DATE,
    per_type: int = 12,
    min_dur: float = 2400,
    max_dur: float = 4800,
) -> list[dict]:
    """Pick sermons published after ``after``, spread evenly over time, per message type.

    Only plain ``Gospel Message`` and ``Teaching Message`` titles are used (no
    conferences, no baptism services). Ids in ``known`` are skipped.
    """
    by_type: dict[str, list[dict]] = {"gospel": [], "ministry": []}
    for e in entries:
        title = (e.get("title") or "").strip()
        d = title_date(title)
        dur = e.get("duration") or 0
        if e["id"] in known or not d or d <= after or not (min_dur <= dur <= max_dur):
            continue
        low = title.lower()
        if low.startswith("gospel message (") or re.match(r"teaching message\s+\(", low):
            kind = "gospel" if low.startswith("gospel") else "ministry"
            by_type[kind].append({"id": e["id"], "title": title, "date": d, "type": kind, "duration": dur})
    out: list[dict] = []
    for items in by_type.values():
        items.sort(key=lambda x: x["date"])
        if len(items) <= per_type:
            out += items
        else:
            step = len(items) / per_type
            out += [items[int(i * step + step / 2)] for i in range(per_type)]
    return sorted(out, key=lambda x: x["date"])


def split_halves(selection: Sequence[dict]) -> dict[str, str]:
    """Assign sermons to ``dev`` or ``test``: per type, sorted by date, alternating (dev first).

    This gives halves that are balanced by type and spread over the same dates.
    """
    out: dict[str, str] = {}
    for kind in sorted({s["type"] for s in selection}):
        items = sorted((s for s in selection if s["type"] == kind), key=lambda s: (s["date"], s["id"]))
        for i, s in enumerate(items):
            out[s["id"]] = "dev" if i % 2 == 0 else "test"
    return out


def download_sermons(selected: Sequence[dict], out_dir: Path = FRESH_RAW) -> int:
    """Run the repo downloader (training/download_sermons.py) for the selected ids."""
    out_dir.mkdir(parents=True, exist_ok=True)
    urls = out_dir / "urls.txt"
    urls.write_text("".join(f"https://www.youtube.com/watch?v={s['id']}\n" for s in selected))
    log = out_dir / "download_log.jsonl"
    argv = [
        sys.executable,
        str(PROJECT_ROOT / "training" / "download_sermons.py"),
        "-s", str(urls),
        "--output-dir", str(out_dir),
        "--metadata-file", str(log),
        "--min-duration", "20",
        "--max-duration", "120",
    ]  # fmt: skip
    return subprocess.run(argv, check=False).returncode  # nosec B603


def local_wavs(out_dir: Path = FRESH_RAW) -> dict[str, Path]:
    """video id -> finished WAV. Only files that the download log lists are used.

    The downloader logs a sermon after the ffmpeg conversion ends, so a WAV that is still
    being written is never returned.
    """
    done: set[str] = set()
    for log in sorted(out_dir.glob("download_log*.jsonl")):
        for row in read_jsonl(log):
            if row.get("status") in ("downloaded", "exists"):
                done.add(row["video_id"])
    found = {}
    for p in sorted(out_dir.rglob("*.wav")):
        vid = video_id_from_name(p.name)
        if vid in done:
            found[vid] = p
    return found


# ---------------------------------------------------------------------------
# Dataset rows
# ---------------------------------------------------------------------------


def make_row(
    *,
    id: str,
    src: str,
    ref: str,
    group: str,
    stratum: str,
    lang: str = "en",
    ref_type: str = "gold",
    ref_source: str = "",
    **extra,
) -> dict:
    row = {
        "id": id,
        "stratum": stratum,
        "src": src,
        "refs": [ref],
        "lang_pair": "en-es" if lang == "en" else "es-en",
        "group": group,
        "lang": lang,
        "ref_type": ref_type,
        "ref_source": ref_source,
    }
    row.update(extra)
    return row


def write_jsonl(path: Path, rows: Sequence[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    return sha256_file(path)


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def register_set(name: str, path: Path, n: int, extra: dict | None = None, registry: Path = REGISTRY) -> dict:
    """Write the sha256 of a set into evals/registry/sets.json (keyed by set name)."""
    data = json.loads(registry.read_text()) if registry.exists() else {}
    entry = {"path": str(path), "sha256": sha256_file(path), "n": n, **(extra or {})}
    data[name] = entry
    registry.parent.mkdir(parents=True, exist_ok=True)
    registry.write_text(json.dumps(data, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    return entry


# ---------------------------------------------------------------------------
# stt_en/test: the four fresh sermons (Deepgram references)
# ---------------------------------------------------------------------------


def tight_span(words: Sequence[dict], start: float, end: float, tol: float = 0.1, pad: float = 0.08):
    """Cut span that follows the words the reference holds.

    The reference of a chunk is the Deepgram words with start >= start - tol and end <= end + tol
    (``training/align_deepgram_chunks.py``). The window cut can hold half words at the edges that
    the reference lacks. This returns (first word start - pad, last word end + pad), or None.
    """
    got = [w for w in words if w["start"] >= start - tol and w["end"] <= end + tol]
    if not got:
        return None
    return round(max(0.0, got[0]["start"] - pad), 3), round(got[-1]["end"] + pad, 3)


def fresh_chunk_specs() -> list[dict]:
    """Map each fresh-eval metadata row to its time span in the long recording.

    The chunk number in ``<source>_NNNNN.wav`` is the position in the per-source list of
    ``eval_fresh_chunks_deduped.json`` (checked: chunk 3 is "There is life in a look ...").
    Each spec also carries the Whisper text of that chunk (for the Deepgram audit).
    """
    tdir = fresh_eval_transcripts_dir()
    if tdir is None:
        raise FileNotFoundError("eval_fresh_transcripts not found")
    chunks = json.loads((tdir / "eval_fresh_chunks_deduped.json").read_text())
    per_source: dict[str, list[dict]] = {}
    for c in chunks:
        per_source.setdefault(c["source"], []).append(c)
    words_by_source: dict[str, list[dict]] = {}
    for dg in tdir.glob("*.deepgram.json"):
        stem = dg.name[: -len(".deepgram.json")]
        if "_(" not in stem:  # the underscore copy of a name holds the same sermon
            words_by_source[stem] = json.loads(dg.read_text())["words"]
    specs = []
    for row in fresh_eval_rows():
        m = re.match(r"(.*)_(\d{5})\.wav$", row["file_name"])
        if not m:
            continue
        source, idx = m[1], int(m[2])
        seg = per_source[source][idx]
        tight = tight_span(words_by_source.get(source, []), seg["start"], seg["end"])
        specs.append(
            {
                "id": f"fresh_{row['sermon_id']}_{idx:05d}",
                "sermon_id": row["sermon_id"],
                "source": source,
                "index": idx,
                "start": tight[0] if tight else seg["start"],
                "end": tight[1] if tight else seg["end"],
                "window": [seg["start"], seg["end"]],
                "tight": tight is not None,
                "ref": row["transcription"],
                "whisper": seg["en"],
            }
        )
    return specs


def build_stt_en_test(root: Path | None = None, *, limit: int | None = None) -> dict:
    """Cut the 2,706 fresh chunks from the long WAVs and add the 4 whole sermons."""
    root = (root or eval_root()) / "stt_en" / "test"
    specs = fresh_chunk_specs()[:limit]
    audio_dir = root / "audio"
    raw = resolve_data("stark_data/raw/eval_fresh")
    if raw is None:
        raise FileNotFoundError("stark_data/raw/eval_fresh not found")
    cache: dict[str, tuple] = {}
    rows = []
    for sp in specs:
        if sp["source"] not in cache:
            cache.clear()
            cache[sp["source"]] = read_wav(raw / f"{sp['source']}.wav")
        samples, sr = cache[sp["source"]]
        out = audio_dir / sp["sermon_id"] / f"{sp['index']:05d}.wav"
        if not out.exists():
            write_wav(out, cut_samples(samples, sp["start"], sp["end"], sr), sr)
        rows.append(
            make_row(
                id=sp["id"],
                src=str(out),
                ref=sp["ref"],
                group=sp["sermon_id"],
                stratum="chunk",
                ref_source="deepgram-nova-3",
                start=sp["start"],
                end=sp["end"],
                duration=round(sp["end"] - sp["start"], 2),
            )
        )
    chunk_sha = write_jsonl(root / "test_chunks.jsonl", rows)
    # Long-form: whole sermon, Deepgram transcript.
    tdir = fresh_eval_transcripts_dir()
    long_rows = []
    for dg in sorted(tdir.glob("*.deepgram.json")):
        stem = dg.name[: -len(".deepgram.json")]
        vid = video_id_from_name(stem)
        wav = raw / f"{stem}.wav"
        if vid is None or not wav.exists() or "_(" in stem:  # skip the duplicate underscore name
            continue
        d = json.loads(dg.read_text())
        long_rows.append(
            make_row(
                id=f"longform_{vid}",
                src=str(wav),
                ref=d["text"],
                group=vid,
                stratum="longform",
                ref_source="deepgram-nova-3",
                duration=round(d.get("duration", 0), 1),
            )
        )
    long_sha = write_jsonl(root / "test_longform.jsonl", long_rows)
    return {
        "chunks": len(rows),
        "longform": len(long_rows),
        "hours": round(sum(r["duration"] for r in rows) / 3600, 2),
        "chunk_sha": chunk_sha,
        "long_sha": long_sha,
    }


# ---------------------------------------------------------------------------
# Audio transcription through agy (hydrogen, neon)
# ---------------------------------------------------------------------------

TRANSCRIBE_SCHEMA = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"file": {"type": "string"}, "text": {"type": "string"}},
                "required": ["file", "text"],
            },
        }
    },
    "required": ["results"],
}

ADJ_SCHEMA = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "file": {"type": "string"},
                    "text": {"type": "string"},
                    "closer": {"type": "string"},
                },
                "required": ["file", "text", "closer"],
            },
        }
    },
    "required": ["results"],
}

AUDIT_SCHEMA = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "file": {"type": "string"},
                    "verdict": {"type": "string"},
                    "text": {"type": "string"},
                },
                "required": ["file", "verdict", "text"],
            },
        }
    },
    "required": ["results"],
}

LANG_NAME = {"en": "English", "es": "Spanish"}


def audio_salt(paths: Sequence[Path]) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(Path(p).read_bytes())
    return h.hexdigest()[:24]


def tmp_root() -> Path:
    p = Path(os.environ.get("STARK_BIG_TMP", "/mnt/e/tmp")) / "stt_batches"
    p.mkdir(parents=True, exist_ok=True)
    return p


def stage_batch(paths: Sequence[Path]) -> tuple[Path, list[str]]:
    """Copy clips to a fresh folder with neutral names c01.wav, c02.wav, ..."""
    d = Path(tempfile.mkdtemp(prefix="b_", dir=tmp_root()))
    names = []
    for i, p in enumerate(paths, 1):
        name = f"c{i:02d}.wav"
        shutil.copyfile(p, d / name)
        names.append(name)
    return d, names


def _call_audio(
    model: str,
    prompt_head: str,
    paths: Sequence[Path],
    schema: dict,
    *,
    extra_lines: Sequence[str] = (),
    complete: Callable = llm.complete_json,
    timeout: float = 600.0,
) -> list[dict]:
    """One agy call on a batch of clips. Returns one result dict per clip, in order.

    Raises ``llm.JudgeError`` when the file names do not match, so the caller can split the batch.
    """
    d, names = stage_batch(paths)
    try:
        listing = "\n".join(f"{n}{extra_lines[i] if extra_lines else ''}" for i, n in enumerate(names))
        prompt = (
            f"{prompt_head}\nThe audio files are in the added folder:\n{listing}\n"
            'Return JSON {"results": [...]} with exactly one entry per file, in the same order, '
            'with the field "file" set to the file name.'
        )
        out = complete(model, prompt, schema, timeout=timeout, add_dirs=[d], cache_salt=audio_salt(paths))
        res = out.get("results")
        if not isinstance(res, list) or len(res) != len(names):
            raise llm.JudgeError(f"expected {len(names)} results")
        for r, n in zip(res, names, strict=True):
            if Path(str(r.get("file", ""))).name != n:
                raise llm.JudgeError(f"file mismatch: wanted {n}, got {r.get('file')}")
        return res
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _split_retry(fn: Callable[[Sequence], list], items: Sequence) -> list:
    try:
        return fn(items)
    except llm.JudgeError:
        if len(items) <= 1:
            raise
        mid = len(items) // 2
        return _split_retry(fn, items[:mid]) + _split_retry(fn, items[mid:])


def transcribe_clips(
    model: str,
    paths: Sequence[Path],
    lang: str = "en",
    *,
    batch_size: int = 1,
    workers: int = 6,
    complete: Callable = llm.complete_json,
) -> list[str]:
    """Verbatim transcripts of clips from one judge. Order matches ``paths``."""
    head = (
        f"Transcribe the {LANG_NAME[lang]} speech in each audio file verbatim, with punctuation and "
        "capitals. Keep Bible names, book names and church terms in their usual spelling. "
        "The clip may start or end in the middle of a word or sentence: write only what you hear. "
        "Return only the transcripts in the JSON, with no comments."
    )

    def run(batch: Sequence[Path]) -> list[str]:
        res = _split_retry(lambda b: _call_audio(model, head, b, TRANSCRIBE_SCHEMA, complete=complete), batch)
        return [str(r["text"]).strip() for r in res]

    batches = [list(paths[i : i + batch_size]) for i in range(0, len(paths), batch_size)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(run, batches))
    return [t for part in parts for t in part]


def normalized_wer(ref: str, hyp: str, lang: str = "en", norm: Callable | None = None) -> float:
    norm = norm or get_normalizer(lang)
    errs, words = segment_errors(ref, hyp, norm)
    if words == 0:
        return 0.0 if errs == 0 else 1.0
    return errs / words


def sym_wer(a: str, b: str, lang: str = "en", norm: Callable | None = None) -> float:
    """Errors between two drafts over the longer draft (symmetric)."""
    norm = norm or get_normalizer(lang)
    na, nb = norm(a), norm(b)
    longer = max(len(na.split()), len(nb.split()))
    if longer == 0:
        return 0.0
    errs, _ = segment_errors(na, nb, None)
    return errs / longer


_BLOCKED = re.compile(
    r"content safety|blocked by|resembles existing|copyrighted|\[[^\]]*(omitted|redacted|removed|filtered)[^\]]*\]",
    re.IGNORECASE,
)


def is_blocked(text: str) -> bool:
    """True when the judge returned a safety-filter notice instead of (or inside) the transcript.

    The agy models block some Bible quotations and hymns (recitation filter). The notice
    is not speech, so it must never become a reference.
    """
    return not text.strip() or bool(_BLOCKED.search(text))


def finalize_row(row: dict) -> dict:
    """Replace a blocked reference with a clean draft, or mark the row ``unusable``.

    Rules: a clean final reference is kept. A blocked final falls back to the first clean
    draft, with confidence ``low`` and ``single_judge`` true (no second opinion). With no
    clean text, the confidence is ``unusable``. ``blocked_drafts`` lists the blocked models.
    """
    row = dict(row)
    drafts = row.get("drafts", {})
    blocked = [m for m, t in drafts.items() if is_blocked(t)]
    if blocked:
        row["blocked_drafts"] = blocked
    if is_blocked(row["refs"][0]):
        clean = [t for m, t in drafts.items() if m not in blocked]
        if clean:
            row["refs"] = [clean[0]]
            row["confidence"] = "low"
            row["single_judge"] = True
        else:
            row["confidence"] = "unusable"
    return row


def adjudicate_clips(
    items: Sequence[tuple[Path, str, str, str]],
    lang: str = "en",
    *,
    model: str = "hydrogen-high",
    batch_size: int = 1,
    workers: int = 4,
    complete: Callable = llm.complete_json,
) -> list[dict]:
    """items: (clip, id, draft_a, draft_b). Returns {"text", "closer"} per item; closer is A, B or neither."""
    head = (
        f"Each audio file has two draft {LANG_NAME[lang]} transcripts, A and B, from two listeners. "
        "Listen to the audio and write the correct verbatim transcript with punctuation. "
        'Set "closer" to "A", "B" or "neither" for the draft nearer to your transcript. '
        "Write only what is said in the audio."
    )

    def run(batch: Sequence[tuple]) -> list[dict]:
        extra = [f"\n  Draft A: {a}\n  Draft B: {b}" for _, _, a, b in batch]
        res = _split_retry(
            lambda bt: _call_audio(
                model,
                head,
                [x[0] for x in bt],
                ADJ_SCHEMA,
                extra_lines=[f"\n  Draft A: {x[2]}\n  Draft B: {x[3]}" for x in bt],
                complete=complete,
            ),
            batch,
        )
        _ = extra
        return [{"text": str(r["text"]).strip(), "closer": str(r["closer"]).strip()} for r in res]

    batches = [list(items[i : i + batch_size]) for i in range(0, len(items), batch_size)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(run, batches))
    return [t for part in parts for t in part]


def silver_references(
    ids: Sequence[str],
    clips: Sequence[Path],
    lang: str = "en",
    *,
    models: tuple[str, str] = ("hydrogen-low", "neon-low"),
    adjudicator: str = "hydrogen-high",
    threshold: float = AGREE_WER,
    batch_size: int = 1,
    workers: int = 6,
    complete: Callable = llm.complete_json,
) -> list[dict]:
    """Silver references for clips: two drafts, adjudication above ``threshold``.

    Returns one dict per clip: ref, confidence (high | medium | low), drafts, agreement_wer,
    adjudicated. Rules:
      - drafts agree (WER <= threshold): ref = first model's draft; high if WER <= 0.03, else medium;
      - drafts disagree: the adjudicator hears the audio with both drafts (order set by the
        clip id hash, so position does not favor a model). medium if the answer is within
        ``threshold`` of at least one draft, else low.
    """
    norm = get_normalizer(lang)
    d1 = transcribe_clips(models[0], clips, lang, batch_size=batch_size, workers=workers, complete=complete)
    d2 = transcribe_clips(models[1], clips, lang, batch_size=batch_size, workers=workers, complete=complete)
    out: list[dict] = []
    todo: list[int] = []
    for i, (a, b) in enumerate(zip(d1, d2, strict=True)):
        w = sym_wer(a, b, lang, norm)
        rec = {
            "ref": a,
            "confidence": "high" if w <= 0.03 else "medium",
            "drafts": {models[0]: a, models[1]: b},
            "agreement_wer": round(w, 4),
            "adjudicated": False,
        }
        if w > threshold:
            todo.append(i)
        out.append(rec)
    if todo:
        flips = {i: int(hashlib.sha256(ids[i].encode()).hexdigest(), 16) % 2 == 1 for i in todo}
        items = [(clips[i], ids[i], d2[i] if flips[i] else d1[i], d1[i] if flips[i] else d2[i]) for i in todo]
        res = adjudicate_clips(
            items, lang, model=adjudicator, batch_size=batch_size, workers=workers, complete=complete
        )
        for i, r in zip(todo, res, strict=True):
            final = r["text"]
            near = min(sym_wer(final, d1[i], lang, norm), sym_wer(final, d2[i], lang, norm))
            out[i].update(
                ref=final,
                adjudicated=True,
                adjudicator=adjudicator,
                closer=(
                    "neither"
                    if r["closer"] not in ("A", "B")
                    else (models[0] if (r["closer"] == "A") != flips[i] else models[1])
                ),
                confidence="medium" if near <= threshold else "low",
            )
    return out


# ---------------------------------------------------------------------------
# Deepgram audit (stt_en/test)
# ---------------------------------------------------------------------------


def pick_audit_sample(
    specs: Sequence[dict], *, n_hard: int = 150, n_random: int = 50, seed: int = 20261216
) -> list[dict]:
    """Top-``n_hard`` chunks where Whisper and Deepgram disagree most, plus ``n_random`` others."""
    norm = get_normalizer("en")
    scored = []
    for sp in specs:
        e, w = segment_errors(sp["ref"], sp["whisper"], norm)
        if w >= 4:
            scored.append((e / w, e, sp))
    scored.sort(key=lambda x: (-x[0], -x[1], x[2]["id"]))
    hard = [dict(sp, disagreement=round(r, 3), stratum="hard") for r, _, sp in scored[:n_hard]]
    hard_ids = {s["id"] for s in hard}
    rest = [
        dict(sp, disagreement=round(r, 3), stratum="random") for r, _, sp in scored[n_hard:] if sp["id"] not in hard_ids
    ]
    random.Random(seed).shuffle(rest)
    return hard + rest[:n_random]


def audit_deepgram(
    sample: Sequence[dict],
    clips: Sequence[Path],
    *,
    models: Sequence[str] = ("hydrogen", "neon"),
    batch_size: int = 1,
    workers: int = 6,
    complete: Callable = llm.complete_json,
) -> list[dict]:
    """Each judge hears the clip with Deepgram and Whisper text (blind A/B) and rules.

    Verdict per judge: "dg" (Deepgram right, Whisper wrong), "whisper", "both", "neither".
    The judge also writes its own transcript, so the error size can be measured.
    """
    norm = get_normalizer("en")
    flips = [int(hashlib.sha256(s["id"].encode()).hexdigest(), 16) % 2 == 1 for s in sample]
    head = (
        "Each audio file has two draft English transcripts, A and B. Listen and decide which draft matches "
        'the speech. Set "verdict" to "A" if only A is correct, "B" if only B is correct, "both" if both are '
        'correct in meaning and wording (ignore punctuation, case, numerals vs words), or "neither". '
        'Set "text" to your own verbatim transcript.'
    )
    results: dict[str, list[dict]] = {}
    for m in models:

        def run(batch: Sequence[int], m=m) -> list[dict]:
            def one(idx: Sequence[int]) -> list[dict]:
                return _call_audio(
                    m,
                    head,
                    [clips[i] for i in idx],
                    AUDIT_SCHEMA,
                    extra_lines=[
                        f"\n  Draft A: {sample[i]['whisper'] if flips[i] else sample[i]['ref']}"
                        f"\n  Draft B: {sample[i]['ref'] if flips[i] else sample[i]['whisper']}"
                        for i in idx
                    ],
                    complete=complete,
                )

            return _split_retry(one, list(batch))

        batches = [list(range(i, min(i + batch_size, len(sample)))) for i in range(0, len(sample), batch_size)]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            parts = list(pool.map(run, batches))
        results[m] = [r for part in parts for r in part]
    out = []
    for i, sp in enumerate(sample):
        rec = {
            "id": sp["id"],
            "sample": sp["stratum"],
            "disagreement": sp["disagreement"],
            "ref": sp["ref"],
            "whisper": sp["whisper"],
            "judges": {},
        }
        for m in models:
            r = results[m][i]
            v = str(r["verdict"]).strip()
            if v in ("A", "B"):
                v = "whisper" if (v == "A") == flips[i] else "dg"
            rec["judges"][m] = {
                "verdict": v.lower() if v in ("both", "neither") else v,
                "wer_vs_dg": round(normalized_wer(str(r["text"]), sp["ref"], "en", norm), 4),
                "text": str(r["text"]).strip(),
            }
        out.append(rec)
    return out


_FILLERS = re.compile(r"\b(uh|um|umm|uhh|hmm|mm|ah|er)\b")


def strip_fillers(text: str) -> str:
    """Deepgram drops filler words by design; compare without them."""
    return re.sub(r"\s+", " ", _FILLERS.sub("", text)).strip()


def audit_material(audit: Sequence[dict], models: Sequence[str] = ("hydrogen", "neon")) -> dict:
    """Size of the Deepgram error, from the judges' own transcripts (needs ``ref`` and ``whisper`` per row).

    Per sample part and judge: mean normalized WER of Deepgram against the judge (fillers removed),
    the same for Whisper, the share of chunks that match exactly, and the share with WER above 0.2.
    The judge transcript has its own errors, so these are upper bounds for the Deepgram error.
    """
    norm = get_normalizer("en")

    def w(ref: str, hyp: str) -> float:
        e, n = segment_errors(strip_fillers(norm(ref)), strip_fillers(norm(hyp)), None)
        return e / max(n, 1)

    out: dict = {}
    for part in ("hard", "random"):
        rows = [a for a in audit if a["sample"] == part and "ref" in a]
        d: dict = {"n": len(rows)}
        for m in models:
            dg = [w(a["judges"][m]["text"], a["ref"]) for a in rows]
            wh = [w(a["judges"][m]["text"], a["whisper"]) for a in rows]
            if rows:
                d[m] = {
                    "dg_wer_vs_judge": round(sum(dg) / len(dg), 4),
                    "whisper_wer_vs_judge": round(sum(wh) / len(wh), 4),
                    "dg_exact": round(sum(x == 0 for x in dg) / len(dg), 4),
                    "dg_over_20pct": round(sum(x > 0.2 for x in dg) / len(dg), 4),
                }
        out[part] = d
    return out


def summarize_audit(audit: Sequence[dict], models: Sequence[str] = ("hydrogen", "neon")) -> dict:
    """Deepgram error rates. 'wrong' = verdict is whisper or neither (Deepgram not right)."""

    def rate(rows, pred):
        return (sum(1 for r in rows if pred(r)) / len(rows)) if rows else None

    def wrong(m):
        return lambda r: r["judges"][m]["verdict"] in ("whisper", "neither")

    summary: dict = {"n": len(audit), "by_sample": {}, "overall_estimate": None}
    for part in ("hard", "random"):
        rows = [r for r in audit if r["sample"] == part]
        s = {"n": len(rows)}
        for m in models:
            s[f"{m}_dg_wrong"] = rate(rows, wrong(m))
            s[f"{m}_mean_wer_vs_dg"] = (sum(r["judges"][m]["wer_vs_dg"] for r in rows) / len(rows)) if rows else None
        s["both_dg_wrong"] = rate(rows, lambda r: all(wrong(m)(r) for m in models))
        s["agree_dg_right"] = rate(rows, lambda r: all(r["judges"][m]["verdict"] in ("dg", "both") for m in models))
        summary["by_sample"][part] = s
    summary["material"] = audit_material(audit, models)
    rnd = summary["by_sample"].get("random", {})
    summary["overall_estimate"] = rnd.get("both_dg_wrong")
    return summary


# ---------------------------------------------------------------------------
# stt_en/test_fresh: new sermons, silver references
# ---------------------------------------------------------------------------


def chunk_sermon(wav: Path, vid: str, out_dir: Path) -> list[dict]:
    """Cut one sermon into chunks. Return chunk metadata rows (no references yet)."""
    samples, sr = read_wav(wav)
    if sr != SR:
        raise ValueError(f"{wav}: expected {SR} Hz, got {sr}")
    rows = []
    for i, sp in enumerate(plan_chunks(samples, sr)):
        out = out_dir / vid / f"{i:04d}.wav"
        if not out.exists():
            write_wav(out, cut_samples(samples, sp.start, sp.end, sr), sr)
        rows.append(
            {
                "id": f"fresh26_{vid}_{i:04d}",
                "group": vid,
                "src": str(out),
                "start": sp.start,
                "end": sp.end,
                "duration": round(sp.duration, 2),
                "speech_ratio": sp.speech_ratio,
                "hard_cut": sp.hard_cut,
            }
        )
    return rows


def build_silver_rows(
    chunks: Sequence[dict],
    strata: dict[str, str],
    *,
    lang: str = "en",
    batch_size: int = 1,
    workers: int = 6,
    complete: Callable = llm.complete_json,
) -> list[dict]:
    res = silver_references(
        [c["id"] for c in chunks],
        [Path(c["src"]) for c in chunks],
        lang,
        batch_size=batch_size,
        workers=workers,
        complete=complete,
    )
    rows = []
    for c, r in zip(chunks, res, strict=True):
        extra = {k: v for k, v in r.items() if k != "ref"}
        extra.update({k: c[k] for k in ("start", "end", "duration", "speech_ratio", "hard_cut") if k in c})
        rows.append(
            make_row(
                id=c["id"],
                src=c["src"],
                ref=r["ref"],
                group=c["group"],
                stratum=strata.get(c["group"], "unknown"),
                lang=lang,
                ref_type="silver",
                ref_source="hydrogen+neon",
                **extra,
            )
        )
    return rows


def decode_to_wav(blob: bytes, dest: Path) -> bool:
    """Decode any audio bytes to 16 kHz mono 16-bit PCM WAV with ffmpeg."""
    proc = subprocess.run(  # nosec B603 B607
        ["ffmpeg", "-loglevel", "error", "-y", "-i", "pipe:0", "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", "-f", "wav", str(dest)],
        input=blob,
        check=False,
        capture_output=True,
    )  # fmt: skip
    return proc.returncode == 0


# ---------------------------------------------------------------------------
# stt_es: FLEURS es_419 and Common Voice
# ---------------------------------------------------------------------------

FLEURS_URL = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/{cfg}/{path}"


def parse_fleurs_tsv(text: str) -> list[dict]:
    """FLEURS tsv columns: id, file, raw transcription, transcription, phonemes, samples, gender."""
    rows = []
    for line in text.splitlines():
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 7:
            continue
        rows.append({"uid": parts[0], "file": parts[1], "raw": parts[2], "norm": parts[3], "gender": parts[6]})
    return rows


def build_fleurs(root: Path | None = None, cfg: str = "es_419", split: str = "test") -> list[dict]:
    import tarfile
    import urllib.request

    root = (root or eval_root()) / "stt_es" / "fleurs"
    audio = root / "audio"
    audio.mkdir(parents=True, exist_ok=True)
    tsv = root / f"{split}.tsv"
    tar = root / f"{split}.tar.gz"
    if not tsv.exists():
        urllib.request.urlretrieve(FLEURS_URL.format(cfg=cfg, path=f"{split}.tsv"), tsv)  # nosec B310
    if not tar.exists():
        urllib.request.urlretrieve(FLEURS_URL.format(cfg=cfg, path=f"audio/{split}.tar.gz"), tar)  # nosec B310
    meta = {r["file"]: r for r in parse_fleurs_tsv(tsv.read_text(encoding="utf-8"))}
    rows = []
    with tarfile.open(tar) as tf:
        for m in tf:
            name = Path(m.name).name
            if name not in meta or not m.isfile():
                continue
            dest = audio / name
            if not dest.exists():
                fh = tf.extractfile(m)
                if fh is None:
                    continue
                if not decode_to_wav(fh.read(), dest):
                    continue
            samples, sr = read_wav(dest)
            r = meta[name]
            rows.append(
                make_row(
                    id=f"fleurs_{cfg}_{split}_{Path(name).stem}",
                    src=str(dest),
                    ref=r["raw"],
                    group=f"fleurs_{r['uid']}",  # the prompt; many speakers read one prompt
                    stratum="fleurs",
                    lang="es",
                    ref_type="gold",
                    ref_source="fleurs-human",
                    duration=round(len(samples) / sr, 2),
                    gender=r["gender"],
                )
            )
    return sorted(rows, key=lambda x: x["id"])


CV_REPO = "fixie-ai/common_voice_17_0"  # ungated parquet mirror of Common Voice 17.0


def build_common_voice(
    root: Path | None = None, n: int = 1000, seed: int = 20261216, lang: str = "es", split: str = "test"
) -> list[dict]:
    """~``n`` random utterances of the Common Voice ``lang`` test split (speaker id is the group)."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    root = (root or eval_root()) / "stt_es" / "common_voice"
    audio = root / "audio"
    audio.mkdir(parents=True, exist_ok=True)
    files = sorted(
        s.rfilename for s in HfApi().dataset_info(CV_REPO).siblings if s.rfilename.startswith(f"{lang}/{split}-")
    )
    cands = []
    for f in files:
        path = hf_hub_download(CV_REPO, f, repo_type="dataset")
        t = pq.read_table(path, columns=["client_id", "sentence", "path"])
        for i, (cid, sent, name) in enumerate(
            zip(*(t.column(c).to_pylist() for c in ("client_id", "sentence", "path")))
        ):
            if len(sent.split()) >= 4:
                cands.append((f, i, cid, sent, name))
    random.Random(seed).shuffle(cands)
    rows = []
    by_file: dict[str, list] = {}
    for c in cands[:n]:
        by_file.setdefault(c[0], []).append(c)
    for f, items in sorted(by_file.items()):
        t = pq.read_table(hf_hub_download(CV_REPO, f, repo_type="dataset"), columns=["audio"])
        col = t.column("audio")
        for _, i, cid, sent, name in items:
            dest = audio / (Path(name).stem + ".wav")
            if not dest.exists() and not decode_to_wav(col[i].as_py()["bytes"], dest):
                continue
            samples, sr = read_wav(dest)
            rows.append(
                make_row(
                    id=f"cv17_{lang}_{split}_{Path(name).stem}",
                    src=str(dest),
                    ref=sent,
                    group="cv_" + hashlib.sha256(cid.encode()).hexdigest()[:10],
                    stratum="common_voice",
                    lang=lang,
                    ref_type="gold",
                    ref_source="common-voice-17-human",
                    duration=round(len(samples) / sr, 2),
                )
            )
    return sorted(rows, key=lambda r: r["id"])


# ---------------------------------------------------------------------------
# Smoke subset
# ---------------------------------------------------------------------------


def build_smoke(
    en_rows: Sequence[dict], es_rows: Sequence[dict], *, n_en: int = 6, n_es: int = 2, seed: int = 20261216
) -> list[dict]:
    """6 EN fresh clips (spread over sermons) and 2 ES FLEURS clips. Short clips, deterministic."""
    rng = random.Random(seed)
    by_group: dict[str, list[dict]] = {}
    for r in en_rows:
        if 8 <= r.get("duration", 0) <= 30 and r.get("confidence", "high") != "low":
            by_group.setdefault(r["group"], []).append(r)
    groups = sorted(by_group)
    rng.shuffle(groups)
    pick = [rng.choice(by_group[g]) for g in groups[:n_en]]
    es = sorted((r for r in es_rows if r["stratum"] == "fleurs"), key=lambda r: r["id"])
    rng.shuffle(es)
    return [dict(r, stratum="smoke_" + r["stratum"]) for r in pick + es[:n_es]]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _json(x) -> None:
    print(json.dumps(x, indent=1, ensure_ascii=False))


def cmd_select(args) -> int:
    from evals.splits import load_sermon_registry

    known = set(load_sermon_registry().by_id)
    entries = []
    for f in args.playlists:
        entries += json.loads(Path(f).read_text())["entries"]
    sel = select_new_sermons(entries, known, per_type=args.per_type)
    out = Path(args.out)
    out.write_text(json.dumps(sel, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(sel)} sermons, {sum(s['duration'] for s in sel) / 3600:.1f} h -> {out}")
    return 0


def cmd_download(args) -> int:
    sel = json.loads(Path(args.selection).read_text())
    return download_sermons(sel[: args.limit] if args.limit else sel)


def cmd_register(args) -> int:
    from evals.splits import add_sermons

    sel = json.loads(Path(args.selection).read_text())
    have = local_wavs()
    halves = split_halves(sel)
    for split in ("dev", "test"):
        entries = [s for s in sel if s["id"] in have and halves[s["id"]] == split]
        n = add_sermons(entries, split, "fresh_2026h2", move_tagged=True)
        print(f"{split}: {len(entries)} sermons ({n} new)")
    return 0


def cmd_en_test(args) -> int:
    info = build_stt_en_test(limit=args.limit)
    _json(info)
    root = eval_root() / "stt_en" / "test"
    register_set("stt_en/test_chunks", root / "test_chunks.jsonl", info["chunks"], {"hours": info["hours"]})
    register_set("stt_en/test_longform", root / "test_longform.jsonl", info["longform"])
    return 0


def cmd_audit(args) -> int:
    root = eval_root() / "stt_en" / "test"
    specs = fresh_chunk_specs()
    sample = pick_audit_sample(specs, n_hard=args.hard, n_random=args.random)
    clips = [root / "audio" / s["sermon_id"] / f"{s['index']:05d}.wav" for s in sample]
    t0 = time.time()
    if args.recompute:  # re-summarize the saved judgments; no LLM call
        by_id = {s["id"]: s for s in specs}
        audit = read_jsonl(root / "deepgram_audit.jsonl")
        for a in audit:
            a["ref"], a["whisper"] = by_id[a["id"]]["ref"], by_id[a["id"]]["whisper"]
    else:
        audit = audit_deepgram(sample, clips, batch_size=args.batch, workers=args.workers)
    (root / "deepgram_audit.jsonl").write_text("".join(json.dumps(a, ensure_ascii=False) + "\n" for a in audit))
    summ = summarize_audit(audit)
    old = root / "deepgram_audit_summary.json"
    summ["seconds"] = (
        json.loads(old.read_text()).get("seconds") if args.recompute and old.exists() else round(time.time() - t0)
    )
    (root / "deepgram_audit_summary.json").write_text(json.dumps(summ, indent=1))
    _json(summ)
    return 0


def cmd_fresh(args) -> int:
    from evals.splits import load_sermon_registry

    root = eval_root() / "stt_en" / "test_fresh"
    sel = json.loads(Path(args.selection).read_text())
    strata = {s["id"]: s["type"] for s in sel}
    wavs = local_wavs()
    ids = [s["id"] for s in sel if s["id"] in wavs]
    reg = load_sermon_registry()
    ids = [i for i in ids if reg.split_of(i) in ("dev", "test")]
    if args.ids:
        want = set(args.ids.split(","))
        ids = [v for v in ids if v in want]
    if args.only:
        ids = ids[: args.only]
    t0 = time.time()
    done = {p.stem for p in (root / "rows").glob("*.jsonl")} if (root / "rows").exists() else set()
    if args.shard:
        k, n = (int(x) for x in args.shard.split("/"))
        ids = [v for i, v in enumerate(ids) if i % n == k]
    for vid in ids:
        if vid in done:
            continue
        chunks = chunk_sermon(wavs[vid], vid, root / "audio")
        if args.max_chunks:  # even spread, for a cost cap
            step = max(1, len(chunks) // args.max_chunks)
            chunks = chunks[::step][: args.max_chunks]
        t1 = time.time()
        rows = build_silver_rows(chunks, strata, batch_size=args.batch, workers=args.workers)
        write_jsonl(root / "rows" / f"{vid}.jsonl", rows)
        print(f"{vid}: {len(rows)} chunks in {time.time() - t1:.0f}s", flush=True)
    if args.no_merge:
        return 0
    return cmd_merge(args, time.time() - t0)


def merge_fresh(root: Path, selection: Sequence[dict] | None = None) -> dict:
    """Merge the per-sermon row files into dev and test files, by the sermon registry.

    Blocked references are repaired or moved out. dev goes to ``stt_en/dev_fresh/dev.jsonl``
    (screen set), test to ``stt_en/test_fresh/test.jsonl`` (release only).
    """
    from evals.splits import load_sermon_registry

    reg = load_sermon_registry()
    base = root.parent
    rows = []
    for p in sorted((root / "rows").glob("*.jsonl")):
        rows += read_jsonl(p)
    rows = [finalize_row(r) for r in rows]
    bad = [r for r in rows if r["confidence"] == "unusable"]
    rows = [r for r in rows if r["confidence"] != "unusable"]
    write_jsonl(root / "excluded_unusable.jsonl", bad)
    info: dict = {"excluded_unusable": len(bad)}
    for split, out in (("dev", base / "dev_fresh" / "dev.jsonl"), ("test", root / "test.jsonl")):
        part = [r for r in rows if reg.split_of(r["group"]) == split]
        sha = write_jsonl(out, part)
        register_set(
            f"stt_en/{split}_fresh",
            out,
            len(part),
            {
                "sermons": len({r["group"] for r in part}),
                "excluded_unusable": len(bad),
                "release_only": split == "test",
            },
        )
        info[split] = {"rows": len(part), "sha": sha}
    return info


def fresh_manifest(selection: Sequence[dict], out_dir: Path = FRESH_RAW) -> list[dict]:
    """Small manifest of the downloaded sermons: id, title, date, type, url, duration, sha256."""
    wavs = local_wavs(out_dir)
    log: dict[str, dict] = {}
    for p in sorted(out_dir.glob("download_log*.jsonl")):
        for row in read_jsonl(p):
            if row.get("status") == "downloaded":
                log.setdefault(row["video_id"], row)
    out = []
    for s in selection:
        if s["id"] not in wavs:
            continue
        r = log.get(s["id"], {})
        out.append(
            {
                "id": s["id"],
                "title": s["title"],
                "date": s["date"],
                "type": s["type"],
                "url": f"https://www.youtube.com/watch?v={s['id']}",
                "duration_seconds": round(r.get("duration_seconds", s["duration"]), 1),
                "downloaded": r.get("download_timestamp"),
                "wav": str(wavs[s["id"]]),
                "sha256": sha256_file(wavs[s["id"]]),
            }
        )
    return out


def cmd_manifest(args) -> int:
    sel = json.loads(Path(args.selection).read_text())
    out = fresh_manifest(sel)
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(out)} sermons, {sum(o['duration_seconds'] for o in out) / 3600:.1f} h -> {args.out}")
    return 0


def cmd_merge(args, seconds: float = 0.0) -> int:
    info = merge_fresh(eval_root() / "stt_en" / "test_fresh")
    info["seconds"] = round(seconds)
    print(json.dumps(info))
    return 0


def set_stats(rows: Sequence[dict]) -> dict:
    """Hours, chunks, sermons, judge agreement, adjudication and confidence of a silver set."""
    n = len(rows)
    if not n:
        return {"chunks": 0}
    agree = sorted(r["agreement_wer"] for r in rows if "agreement_wer" in r)
    conf: dict[str, int] = {}
    for r in rows:
        conf[r.get("confidence", "gold")] = conf.get(r.get("confidence", "gold"), 0) + 1
    adj = [r for r in rows if r.get("adjudicated")]
    return {
        "chunks": n,
        "groups": len({r["group"] for r in rows}),
        "hours": round(sum(r["duration"] for r in rows) / 3600, 2),
        "mean_agreement_wer": round(sum(agree) / len(agree), 4) if agree else None,
        "median_agreement_wer": agree[len(agree) // 2] if agree else None,
        "p95_agreement_wer": agree[int(len(agree) * 0.95)] if agree else None,
        "exact_agreement": round(sum(a == 0 for a in agree) / len(agree), 4) if agree else None,
        "adjudicated": len(adj),
        "adjudication_rate": round(len(adj) / n, 4),
        "confidence": conf,
        "hard_cut_rate": round(sum(bool(r.get("hard_cut")) for r in rows) / n, 4),
        "by_type": {t: sum(r["stratum"] == t for r in rows) for t in sorted({r["stratum"] for r in rows})},
    }


def cmd_stats(args) -> int:
    root = eval_root()
    out = {}
    for name, rel in (
        ("stt_en/test_chunks", "stt_en/test/test_chunks.jsonl"),
        ("stt_en/dev_fresh", "stt_en/dev_fresh/dev.jsonl"),
        ("stt_en/test_fresh", "stt_en/test_fresh/test.jsonl"),
        ("stt_es/fleurs_dev", "stt_es/fleurs_dev.jsonl"),
        ("stt_es/common_voice_dev", "stt_es/common_voice_dev.jsonl"),
        ("stt_es/fleurs_test", "stt_es/fleurs_test.jsonl"),
        ("stt_es/common_voice_test", "stt_es/common_voice_test.jsonl"),
        ("stt_smoke", "stt_smoke/smoke.jsonl"),
    ):
        if (root / rel).exists():
            out[name] = set_stats(read_jsonl(root / rel))
    _json(out)
    return 0


def cmd_es(args) -> int:
    root = eval_root() / "stt_es"
    info = {}
    for split, fsplit, cvsplit in (("test", "test", "test"), ("dev", "dev", "validation")):
        rows = build_fleurs(split=fsplit)
        write_jsonl(root / f"fleurs_{split}.jsonl", rows)
        register_set(
            f"stt_es/fleurs_{split}",
            root / f"fleurs_{split}.jsonl",
            len(rows),
            {"hours": round(sum(r["duration"] for r in rows) / 3600, 2), "release_only": split == "test"},
        )
        info[f"fleurs_{split}"] = len(rows)
        if not args.skip_cv:
            cv = build_common_voice(n=args.cv_n, split=cvsplit)
            write_jsonl(root / f"common_voice_{split}.jsonl", cv)
            register_set(
                f"stt_es/common_voice_{split}",
                root / f"common_voice_{split}.jsonl",
                len(cv),
                {"hours": round(sum(r["duration"] for r in cv) / 3600, 2), "release_only": split == "test"},
            )
            info[f"common_voice_{split}"] = len(cv)
    print(json.dumps(info))
    return 0


def cmd_smoke(args) -> int:
    en = read_jsonl(eval_root() / "stt_en" / "dev_fresh" / "dev.jsonl")
    es = read_jsonl(eval_root() / "stt_es" / "fleurs_dev.jsonl")
    rows = build_smoke(en, es)
    p = eval_root() / "stt_smoke" / "smoke.jsonl"
    write_jsonl(p, rows)
    register_set("stt_smoke", p, len(rows))
    print(f"{len(rows)} smoke clips")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("select")
    p.add_argument("playlists", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--per-type", type=int, default=12)
    p.set_defaults(fn=cmd_select)
    p = sub.add_parser("download")
    p.add_argument("selection")
    p.add_argument("--limit", type=int)
    p.set_defaults(fn=cmd_download)
    p = sub.add_parser("register")
    p.add_argument("selection")
    p.set_defaults(fn=cmd_register)
    p = sub.add_parser("en-test")
    p.add_argument("--limit", type=int)
    p.set_defaults(fn=cmd_en_test)
    p = sub.add_parser("audit")
    p.add_argument("--hard", type=int, default=150)
    p.add_argument("--random", type=int, default=50)
    p.add_argument("--recompute", action="store_true")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--workers", type=int, default=6)
    p.set_defaults(fn=cmd_audit)
    p = sub.add_parser("fresh")
    p.add_argument("selection")
    p.add_argument("--only", type=int)
    p.add_argument("--max-chunks", type=int)
    p.add_argument("--ids", help="comma list of sermon ids to handle")
    p.add_argument("--shard", help="k/n: handle every n-th sermon, starting at k")
    p.add_argument("--no-merge", action="store_true", help="skip the final merge (for parallel shards)")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--workers", type=int, default=6)
    p.set_defaults(fn=cmd_fresh)
    p = sub.add_parser("manifest")
    p.add_argument("selection")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_manifest)
    p = sub.add_parser("merge")
    p.set_defaults(fn=cmd_merge)
    p = sub.add_parser("es")
    p.add_argument("--skip-cv", action="store_true")
    p.add_argument("--cv-n", type=int, default=1000)
    p.set_defaults(fn=cmd_es)
    p = sub.add_parser("stats")
    p.set_defaults(fn=cmd_stats)
    p = sub.add_parser("smoke")
    p.set_defaults(fn=cmd_smoke)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())

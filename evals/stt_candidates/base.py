"""Common interface for the STT screen candidates.

Every adapter has the same two calls:

    cand = get_candidate("cohere-nano")
    cand.load("cuda", batch_size=8)
    texts = cand.transcribe(["a.wav", "b.wav"], "en")

`transcribe` returns one string per path, in order. After a call, `lang_ids` holds
the language that the model detected for each path, or None when the model gives
no language result. An adapter never loads its model library at import time, so
the unit tests can import every adapter without a GPU stack.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
LOCK_PATH = Path(__file__).resolve().parents[2] / "models.lock.json"


def lock_revision(key: str, lock_path: Path | None = None) -> tuple[str, str | None]:
    """Return (repo_id, pinned revision) of a screen entry in models.lock.json."""
    entry = json.loads((lock_path or LOCK_PATH).read_text(encoding="utf-8"))["models"][key]
    return entry["repo_id"], entry.get("revision")


def resolve_snapshot(key: str, local_only: bool = True) -> str:
    """Local path of the pinned snapshot. No unpinned download happens here.

    When the lock entry lists `required_files`, only those are asked for: a cache that holds them is complete even
    without README.md or .gitattributes (as `engines/model_paths.py` does with `allow_patterns`).
    """
    from huggingface_hub import snapshot_download

    entry = json.loads(LOCK_PATH.read_text(encoding="utf-8"))["models"][key]
    kw = {"revision": entry.get("revision"), "local_files_only": local_only}
    if entry.get("required_files"):
        kw["allow_patterns"] = list(entry["required_files"])
    return snapshot_download(entry["repo_id"], **kw)


def load_audio_16k(path: str) -> np.ndarray:
    """Mono float32 audio at 16 kHz."""
    import soundfile as sf

    data, sr = sf.read(path, dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if sr != SAMPLE_RATE:
        n = round(len(mono) * SAMPLE_RATE / sr)
        mono = np.interp(np.linspace(0, len(mono) - 1, n), np.arange(len(mono)), mono).astype(np.float32)
    return mono


def chunked(items: list, size: int):
    size = max(1, int(size))
    for i in range(0, len(items), size):
        yield items[i : i + size]


class SttCandidate:
    """Base class. A subclass sets `lock_entry` (the models.lock.json entry) and fills `_load`/`_transcribe`."""

    name = "base"
    lock_entry = ""
    langs: tuple[str, ...] = ("en", "es")
    supports_stream = False

    def __init__(self) -> None:
        self.device = "cpu"
        self.opts: dict = {}
        self.loaded = False
        self.lang_ids: list[str | None] = []
        self.extras: list[dict] = []  # optional extra per-clip fields of the last call, one dict per path

    def load(self, device: str = "cuda", **opts) -> None:
        self.device = device
        self.opts = opts
        self._load()
        self.loaded = True

    def transcribe(self, paths: list[str], lang: str) -> list[str]:
        if not self.loaded:
            raise RuntimeError(f"{self.name}: call load() first")
        if lang not in self.langs:
            raise ValueError(f"{self.name}: language {lang!r} is not in {self.langs}")
        out: list[str] = []
        self.lang_ids = []
        self.extras = []
        bs = int(self.opts.get("batch_size", 1))
        for group in chunked(list(paths), bs):
            texts, ids = self._transcribe(group, lang)
            if len(texts) != len(group):
                raise RuntimeError(f"{self.name}: {len(texts)} outputs for {len(group)} clips")
            out.extend(t.strip() for t in texts)
            self.lang_ids.extend(ids)
        return out

    def unload(self) -> None:
        self._unload()
        self.loaded = False
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def describe(self) -> dict:
        return {"name": self.name, "lock_entry": self.lock_entry, "device": self.device, "opts": self.opts}

    def decoding(self) -> dict:
        """Decoding settings for the report. Subclasses add `beam` when they know it."""
        return {"beam": self.opts.get("beam", "model default")}

    # Hooks for subclasses.
    def _load(self) -> None:
        raise NotImplementedError

    def _transcribe(self, paths: list[str], lang: str) -> tuple[list[str], list[str | None]]:
        raise NotImplementedError

    def _unload(self) -> None:
        for attr in ("model", "processor"):
            if hasattr(self, attr):
                setattr(self, attr, None)


def torch_dtype(device: str, name: str | None = None):
    """bfloat16 on CUDA, float32 on CPU, unless a name is given."""
    import torch

    if name:
        return getattr(torch, name)
    return torch.bfloat16 if device.startswith("cuda") else torch.float32

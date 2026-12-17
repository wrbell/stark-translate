"""Shared product profiles. Importable by setup and preflight without ML runtimes."""

from __future__ import annotations

import os
import sys
from dataclasses import asdict, dataclass

# Canonical tier names, lowest to highest. ``nano-quality`` is a nano variant.
PROFILE_NAMES = ("nano", "nano-quality", "mini", "standard", "heavy")
# Old names stay accepted everywhere and resolve to the canonical profile.
PROFILE_ALIASES = {"lite-cpu": "nano", "lite-cpu-quality": "nano-quality", "lite-cuda-8gb": "mini"}
ACCEPTED_PROFILE_NAMES = PROFILE_NAMES + tuple(PROFILE_ALIASES)
# Profiles that use the standard stack (full platform model selection).
_STANDARD_STACK = ("standard", "heavy")


def canonical_profile_name(name: str) -> str:
    """Map an accepted name, old or new, to its canonical tier name."""
    return PROFILE_ALIASES.get(name, name)


def deprecation_note(name: str | None) -> str | None:
    """One-line note for an old profile name; None for a canonical name."""
    if name in PROFILE_ALIASES:
        return f"note: profile {name!r} is deprecated; use {PROFILE_ALIASES[name]!r}"
    return None


def announce_profile(name: str | None, stream=None) -> None:
    """Print the deprecation note (old names) and the heavy note, once per call."""
    out = stream or sys.stderr
    note = deprecation_note(name)
    if note:
        print(note, file=out)
    if name and canonical_profile_name(name) == "heavy":
        print(HEAVY_NOTE, file=out)


def is_lite_name(name: str | None) -> bool:
    """True for a lite tier name, old or new. Cheap: no other import needed."""
    return canonical_profile_name(name or "standard") not in _STANDARD_STACK


HEAVY_NOTE = "note: heavy has no own stack yet; it runs the standard stack"


@dataclass(frozen=True)
class TierBudget:
    """Documented admission budget for a tier. None means TBD (no source yet)."""

    hardware: str
    min_vram_gb: float | None  # CUDA VRAM ceiling the tier is sized for
    min_mac_gb: float | None  # Mac unified memory the tier is sized for
    ram_gb: int | None
    latency_target: str


TIER_BUDGETS = {
    "nano": TierBudget("CPU only, 4 physical cores", None, None, 8, "TBD (no Lite latency gate has passed)"),
    "nano-quality": TierBudget("CPU only, 4 physical cores", None, None, 16, "TBD (no Lite latency gate has passed)"),
    "mini": TierBudget("8 GB CUDA (RTX 2070 class), sm_75+", 8, None, 16, "TBD (nothing has run on a 2070)"),
    "standard": TierBudget(
        "Mac M3 18 GB, or 12 GB-class CUDA", 12, 16, None, "sub-second final delivery (goal; not yet met)"
    ),
    "heavy": TierBudget("16 GB or more CUDA, or a high-memory Mac", 16, 32, None, "TBD (no heavy stack yet)"),
}
# Admission uses these margins so a card that reports slightly under its label still fits.
_VRAM_MARGIN = 0.95


@dataclass(frozen=True)
class Hardware:
    kind: str  # "cpu", "cuda" or "mac"
    vram_gb: float = 0.0
    ram_gb: float = 0.0


def detect_hardware() -> Hardware:
    """Cheap hardware probe: nvidia-smi, then Apple Silicon unified memory. Never raises."""
    import platform
    import subprocess

    ram = 0.0
    try:
        import psutil

        ram = psutil.virtual_memory().total / 1024**3
    except Exception:
        pass
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.splitlines()
        vram = max(float(line) for line in out if line.strip()) / 1024
        if vram > 0:
            return Hardware("cuda", vram, ram)
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    if platform.system() == "Darwin" and platform.machine() in ("arm64", "aarch64"):
        return Hardware("mac", 0.0, ram)
    return Hardware("cpu", 0.0, ram)


def suggest_tier(hw: Hardware) -> str:
    """Highest tier whose budget fits the hardware. CPU-only and small Macs get nano."""
    budget = TIER_BUDGETS
    if hw.kind == "cuda":
        for tier in ("heavy", "standard", "mini"):
            if hw.vram_gb >= (budget[tier].min_vram_gb or 0) * _VRAM_MARGIN:
                return tier
    elif hw.kind == "mac":
        for tier in ("heavy", "standard"):
            if hw.ram_gb >= (budget[tier].min_mac_gb or 0) * _VRAM_MARGIN:
                return tier
    return "nano"


def tier_rank(name: str) -> int:
    canonical = canonical_profile_name(name)
    return PROFILE_NAMES.index("nano" if canonical == "nano-quality" else canonical)


def admission_note(requested: str, hw: Hardware) -> tuple[bool, str]:
    """(fits, message). A request above the suggested tier warns; it never fails."""
    name = canonical_profile_name(requested)
    best = suggest_tier(hw)
    where = {
        "cpu": "CPU only",
        "cuda": f"{hw.vram_gb:.1f} GiB CUDA VRAM",
        "mac": f"Mac with {hw.ram_gb:.0f} GiB memory",
    }
    text = f"{where[hw.kind]}: highest fitting tier is {best}"
    if tier_rank(name) > tier_rank(best):
        return False, f"{text}. Requested {name} is above this hardware; expect failures or slow captions."
    return True, f"{text}. Requested {name} fits."


@dataclass(frozen=True)
class RuntimeProfile:
    name: str
    backend: str
    stt_model: str | None = None
    stt_compute_type: str | None = None
    stt_threads: int = 3
    stt_workers: int = 1
    marian_threads: int = 1
    final_engine: str | None = None
    translation_model: str | None = None
    vad_backend: str | None = None
    ram_floor_gb: int = 8
    physical_core_floor: int = 4
    vram_floor_gb: int = 0

    @property
    def lite(self) -> bool:
        return self.name not in _STANDARD_STACK

    @property
    def tier(self) -> str:
        return "nano" if self.name == "nano-quality" else self.name

    def to_dict(self) -> dict:
        return asdict(self)

    def model_keys(self, include: list[str] | None = None, manifest: dict | None = None) -> set[str]:
        if not self.lite:
            raise ValueError("Standard model selection uses the backend manifest")
        keys = {
            self.stt_model,
            "silero-vad-onnx",
            "marian-en-es",
            "marian-es-en",
            "marian-ct2-en-es",
            "marian-ct2-es-en",
        }
        if self.translation_model:
            keys.add(self.translation_model)
        groups = set(include or [])
        if groups - {"tts"}:
            raise ValueError("Lite profiles accept only --include tts; choose nano-quality for E2B")
        if manifest:
            keys.update(k for k, v in manifest.items() if v.get("optional_group") in groups)
        return {k for k in keys if k is not None}


def resolve_profile(name: str | None = None, backend: str = "auto") -> RuntimeProfile:
    name = name or os.environ.get("STARK_PROFILE", "standard")
    if name not in ACCEPTED_PROFILE_NAMES:
        raise ValueError(f"Unknown profile {name!r}; choose {', '.join(PROFILE_NAMES)}")
    name = canonical_profile_name(name)
    if name in _STANDARD_STACK:
        return RuntimeProfile(name, backend)
    selected = "cuda" if name == "mini" else "cpu"
    if backend not in ("auto", selected):
        raise ValueError(f"Profile {name} requires backend {selected}, not {backend}")
    quality = name != "nano"
    return RuntimeProfile(
        name,
        selected,
        stt_model="whisper-large-v3-turbo" if selected == "cuda" else "whisper-small",
        stt_compute_type="int8_float16" if selected == "cuda" else "int8",
        final_engine="llamacpp" if quality else "marian",
        translation_model="gemma-4-e2b-it-q4km.gguf" if quality else None,
        vad_backend="onnx",
        ram_floor_gb=16 if quality else 8,
        vram_floor_gb=8 if selected == "cuda" else 0,
    )


def apply_profile(settings, name: str | None = None, backend: str = "auto") -> RuntimeProfile:
    """Apply bounded product policy once, after CLI overrides, before model loads."""
    profile = resolve_profile(name, backend)
    settings.profile = profile.name
    if profile.name == "heavy":
        print(HEAVY_NOTE, file=sys.stderr)
    if not profile.lite:
        return profile
    settings.backend = profile.backend
    settings.run_ab = False
    settings.multiprocess = False
    settings.low_vram = profile.final_engine == "marian"
    settings.stt.backend = "faster-whisper"
    settings.stt.whisper_cuda_model = profile.stt_model
    settings.stt.whisper_cuda_compute_type = profile.stt_compute_type
    settings.stt.cpu_threads = profile.stt_threads
    settings.stt.num_workers = profile.stt_workers
    settings.stt.local_files_only = True
    settings.stt.fallback_on_low_conf = False
    settings.vad.backend = "onnx"
    settings.translation.marian_backend = "ct2"
    settings.translation.marian_device = "cpu"
    settings.translation.marian_compute_type = "int8"
    settings.translation.marian_intra_threads = profile.marian_threads
    settings.translation.model_family = "gemma4"
    settings.translation.mlx_mts = False
    settings.cuda.engine = "llamacpp" if profile.final_engine == "llamacpp" else "auto"
    settings.cuda.use_speculative = False
    return profile


def session_overrides(name: str | None = None, backend: str = "auto") -> dict:
    """Public operator adapter: canonical options shown and passed to subprocess."""
    p = resolve_profile(name, backend)
    if not p.lite:
        return {"profile": p.name}
    return {
        "profile": p.name,
        "backend": p.backend,
        "stt_backend": "faster-whisper",
        "model_family": "gemma4",
        "gemma4_size": "e2b",
        "engine": "llamacpp" if p.final_engine == "llamacpp" else "auto",
        "low_vram": p.final_engine == "marian",
        "run_ab": False,
    }


def resolve_profile_model(key: str, *, models_dir=None, project_root=None):
    """Resolve registered profile artifacts; reject unversioned same-name folders."""
    import json
    from pathlib import Path

    from engines.model_paths import load_model_manifest, resolve_marian_ct2, resolve_model_path

    entry = load_model_manifest(project_root)["models"][key]
    if entry.get("type") == "derived-ct2":
        return resolve_marian_ct2(
            entry["direction"], models_dir=models_dir, project_root=project_root, managed_only=True
        )
    found = resolve_model_path(key, models_dir=models_dir, project_root=project_root, local_only=True)
    if found is None or entry.get("type") != "hf-snapshot":
        return found
    path = Path(found)
    if path.parent.name == "snapshots" and path.name == entry["revision"]:
        return found
    try:
        installed = json.loads((path / ".installed").read_text())
        if installed.get("repo_id") == entry["repo_id"] and installed.get("revision") == entry["revision"]:
            return found
    except (OSError, ValueError, AttributeError):
        pass
    return None

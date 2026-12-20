"""`scripts/cuda/replay_identity.sh`: the replay reads the pinned snapshots from the replay cache, not the env cache.

`stark-env.sh` exports HF_HUB_CACHE (the E: screen cache), so a `${HF_HUB_CACHE:-default}` in the script never
used the default; setup then failed offline ("Offline pinned snapshot missing"). A stub freeze_baseline.sh
records the environment it gets. No GPU, no model.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "cuda" / "replay_identity.sh"
STUB = 'mkdir -p "$OUT"; printf "%s\\n" "$HF_HUB_CACHE" > "$OUT/hub_cache.txt"\n'


def _run(tmp_path: Path, **env: str) -> str:
    checkout, main, out = tmp_path / "co", tmp_path / "main", tmp_path / "out"
    (checkout / "scripts" / "cuda").mkdir(parents=True)
    (checkout / "scripts" / "cuda" / "freeze_baseline.sh").write_text(STUB, encoding="utf-8")
    (main / "adapters").mkdir(parents=True)
    base = {k: v for k, v in os.environ.items() if k != "REPLAY_HF_HUB_CACHE"}
    full = {
        **base,
        "STARK_MAIN_CHECKOUT": str(main),
        "ARCHIVE_ROOT": str(tmp_path / "archive"),
        "HF_HUB_CACHE": "/env/cache/that/lacks/the/pins",
        **env,
    }
    subprocess.run(["bash", str(SCRIPT), str(checkout), str(out)], env=full, check=True, capture_output=True)
    return (out / "hub_cache.txt").read_text(encoding="utf-8").strip()


def test_replay_ignores_the_env_hub_cache_by_default(tmp_path):
    assert _run(tmp_path) == "/mnt/d/Data/stt-data/cache/hub"


def test_replay_hub_cache_can_be_set_explicitly(tmp_path):
    assert _run(tmp_path, REPLAY_HF_HUB_CACHE="/some/other/hub") == "/some/other/hub"

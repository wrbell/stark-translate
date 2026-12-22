"""The HF Whisper turbo base under the W16/W17 adapters is pinned (training and merge only)."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_hf_turbo_base_is_pinned_for_training_only():
    entry = json.loads((ROOT / "models.lock.json").read_text())["models"]["whisper-large-v3-turbo-hf"]
    assert entry["repo_id"] == "openai/whisper-large-v3-turbo"
    assert re.fullmatch(r"[0-9a-f]{40}", entry["revision"])
    assert entry["required_for"] == []  # never installed by setup; the live path uses the CT2 export
    assert "model.safetensors" in entry["required_files"]

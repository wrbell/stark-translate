"""The adapter merge loads the base fully on the CPU. No model loads (fakes only)."""

from __future__ import annotations

import sys
import types

from training import export_gguf


def test_merge_loads_the_base_on_cpu_without_offload(monkeypatch, tmp_path):
    seen = {}

    class Merged:
        def save_pretrained(self, path, safe_serialization=True):
            seen["saved"] = path

    class Peft:
        @staticmethod
        def from_pretrained(base, path):
            return types.SimpleNamespace(merge_and_unload=lambda: Merged())

    def from_pretrained(model_id, **kw):
        seen["kw"] = kw
        return object()

    tf = types.SimpleNamespace(
        AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=from_pretrained),
        AutoTokenizer=types.SimpleNamespace(
            from_pretrained=lambda *a, **k: types.SimpleNamespace(save_pretrained=lambda p: None)
        ),
    )
    monkeypatch.setitem(sys.modules, "transformers", tf)
    monkeypatch.setitem(sys.modules, "peft", types.SimpleNamespace(PeftModel=Peft))
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(bfloat16="bf16"))
    export_gguf.merge_adapter_to_bf16("base", tmp_path / "adapter", tmp_path / "out")
    # device_map="auto" offloads E4B (bf16 + PLE > 16 GB) and the tied lm_head then fails to save
    assert seen["kw"]["device_map"] == "cpu"
    assert seen["saved"] == str(tmp_path / "out")

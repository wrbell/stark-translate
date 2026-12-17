"""Tier ladder: aliases, hardware admission, warnings and CLI names. No GPU, no model loads."""

from __future__ import annotations

import dataclasses

import pytest

from stark_translate import profiles
from stark_translate.profiles import (
    Hardware,
    admission_note,
    announce_profile,
    apply_profile,
    resolve_profile,
    suggest_tier,
)

# Old profile fields, frozen from the pre-ladder code (name excluded: it is now canonical).
OLD_FIELDS = {
    "lite-cpu": dict(
        backend="cpu", stt_model="whisper-small", stt_compute_type="int8", final_engine="marian",
        translation_model=None, vad_backend="onnx", ram_floor_gb=8, vram_floor_gb=0,
    ),
    "lite-cpu-quality": dict(
        backend="cpu", stt_model="whisper-small", stt_compute_type="int8", final_engine="llamacpp",
        translation_model="gemma-4-e2b-it-q4km.gguf", vad_backend="onnx", ram_floor_gb=16, vram_floor_gb=0,
    ),
    "lite-cuda-8gb": dict(
        backend="cuda", stt_model="whisper-large-v3-turbo", stt_compute_type="int8_float16",
        final_engine="llamacpp", translation_model="gemma-4-e2b-it-q4km.gguf", vad_backend="onnx",
        ram_floor_gb=16, vram_floor_gb=8,
    ),
}  # fmt: skip
SHARED = dict(stt_threads=3, stt_workers=1, marian_threads=1, physical_core_floor=4)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("STARK_PROFILE", "standard")


@pytest.mark.parametrize("old", sorted(OLD_FIELDS))
def test_alias_resolves_to_identical_profile(old):
    new = profiles.PROFILE_ALIASES[old]
    a, b = resolve_profile(old), resolve_profile(new)
    assert a == b and a.name == new
    expected = {**OLD_FIELDS[old], **SHARED}
    for field in dataclasses.fields(a):
        if field.name != "name":
            assert getattr(a, field.name) == expected[field.name], field.name
    assert a.lite


def test_standard_unchanged_and_heavy_is_standard_stack():
    std, heavy = resolve_profile("standard", "mlx"), resolve_profile("heavy", "mlx")
    assert dataclasses.replace(heavy, name="standard") == std
    assert not heavy.lite


def test_aliases_apply_the_same_settings():
    from settings import PipelineSettings

    for old, new in profiles.PROFILE_ALIASES.items():
        a, b = PipelineSettings(), PipelineSettings()
        apply_profile(a, old)
        apply_profile(b, new)
        assert a.model_dump() == b.model_dump()
        assert profiles.session_overrides(old) == profiles.session_overrides(new)


@pytest.mark.parametrize(
    "hw,tier",
    [
        (Hardware("cpu", 0, 16), "nano"),
        (Hardware("cuda", 8, 16), "mini"),
        (Hardware("cuda", 8191 / 1024, 16), "mini"),
        (Hardware("cuda", 12, 32), "standard"),
        (Hardware("cuda", 16, 32), "heavy"),
        (Hardware("cuda", 4, 32), "nano"),
        (Hardware("mac", 0, 18), "standard"),
        (Hardware("mac", 0, 64), "heavy"),
        (Hardware("mac", 0, 8), "nano"),
    ],
)
def test_hardware_admission(hw, tier):
    assert suggest_tier(hw) == tier


def test_oversized_request_warns_and_fitting_request_passes():
    fits, text = admission_note("heavy", Hardware("cuda", 8, 16))
    assert not fits and "mini" in text and "above this hardware" in text
    assert admission_note("lite-cuda-8gb", Hardware("cuda", 8, 16))[0]
    assert admission_note("nano-quality", Hardware("cpu", 0, 16))[0]
    assert not admission_note("mini", Hardware("cpu", 0, 16))[0]


def test_preflight_check_warns_never_fails():
    from operator_app.preflight import check_tier

    assert check_tier("heavy", Hardware("cpu", 0, 16))["status"] == "warn"
    ok = check_tier("heavy", Hardware("mac", 0, 64))
    assert ok["status"] == "pass" and "no own stack" in ok["detail"]
    assert check_tier("lite-cpu", Hardware("cpu", 0, 8))["status"] == "pass"


def test_detect_hardware_cuda_and_cpu(monkeypatch):
    import subprocess

    def fake(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 0, stdout="12288\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake)
    hw = profiles.detect_hardware()
    assert hw.kind == "cuda" and hw.vram_gb == 12 and suggest_tier(hw) == "standard"

    def missing(cmd, **kw):
        raise FileNotFoundError

    monkeypatch.setattr(subprocess, "run", missing)
    monkeypatch.setattr("platform.system", lambda: "Linux")
    assert profiles.detect_hardware().kind == "cpu"
    monkeypatch.setattr("platform.system", lambda: "Darwin")
    monkeypatch.setattr("platform.machine", lambda: "arm64")
    assert profiles.detect_hardware().kind == "mac"


def test_deprecation_and_heavy_notes(capsys):
    announce_profile("lite-cpu")
    announce_profile("nano")
    announce_profile("heavy")
    err = capsys.readouterr().err.splitlines()
    assert err == [
        "note: profile 'lite-cpu' is deprecated; use 'nano'",
        profiles.HEAVY_NOTE,
    ]


def test_tier_budgets_cover_every_tier():
    assert set(profiles.TIER_BUDGETS) == set(profiles.PROFILE_NAMES)


@pytest.mark.parametrize("name", [*profiles.PROFILE_NAMES, *profiles.PROFILE_ALIASES])
def test_cli_accepts_old_and_new_names(name, monkeypatch, capsys):
    import operator_app.cli as cli

    seen = {}
    monkeypatch.setattr(cli, "cmd_doctor", lambda args: seen.setdefault("profile", args.profile) and 0)
    monkeypatch.delenv("STARK_PROFILE", raising=False)
    assert cli.main(["doctor", "--profile", name]) == 0
    assert seen["profile"] == profiles.canonical_profile_name(name)
    assert ("deprecated" in capsys.readouterr().err) == (name in profiles.PROFILE_ALIASES)
    monkeypatch.delenv("STARK_PROFILE", raising=False)


def test_cli_rejects_unknown_name():
    import operator_app.cli as cli

    with pytest.raises(SystemExit):
        cli.main(["doctor", "--profile", "giant"])

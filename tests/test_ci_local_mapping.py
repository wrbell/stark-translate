"""ci_local.sh maps changed files to tests (plan-only mode, no checks run)."""

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _plan(files: str) -> set[str]:
    env = {**os.environ, "CI_LOCAL_FILES": files, "CI_LOCAL_PLAN_ONLY": "1"}
    out = subprocess.run(
        ["bash", str(ROOT / "scripts" / "ci_local.sh")],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return {ln.removeprefix("plan: ") for ln in out.splitlines() if ln.startswith("plan: ")}


def test_evals_edit_selects_every_evals_test():
    plan = _plan("evals/gate.py")
    expected = {f"tests/{p.name}" for p in (ROOT / "tests").glob("test_evals*.py")}
    assert "tests/test_evals_metrics.py" in plan
    assert expected <= plan


def test_non_evals_edit_does_not_select_evals_tests():
    assert "tests/test_evals_metrics.py" not in _plan("features/verses.py")

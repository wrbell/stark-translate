"""Test-set guard and ledger (DESIGN.md rule 4).

`screen` runs on `dev`. `test` runs only at `release`, and each run is logged in
`evals/registry/test_ledger.jsonl`. The ledger file is created on the first record.

A set is a test set when any of these is true:
- a row has `"split": "test"` (term items and any set that carries the field);
- "test" is a whole token of the file name (`test.jsonl`, `test_*.jsonl`, `*_test.jsonl`, and the STT
  screen's `<cand>__<name>_test.set.jsonl` copy); MT and STT set rows carry no split field;
- the parent folder name is `test` (for example `stt_en/test/`).

The sealed 20 % of `test` for milestone audits is not enforced here.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

LEDGER = Path(__file__).parent / "registry" / "test_ledger.jsonl"


def _name_is_test(path: Path) -> bool:
    # "test" as a whole token of the file name (split on "_", "-", "." and "__"), so the STT screen's copy
    # <cand>__<folder>_<file>.set.jsonl of a test set is caught too; "contest" or "latest" are not.
    tokens = re.split(r"[_.\-]+", path.name.removesuffix(".jsonl"))
    return "test" in tokens or path.parent.name == "test"


def is_test_name(path) -> bool:
    """True when the file or folder name marks a test set (no row scan)."""
    return _name_is_test(Path(path))


def _row_is_test(row) -> bool:
    split = row.get("split") if isinstance(row, dict) else getattr(row, "split", None)
    return split == "test"


def has_test_rows(path) -> bool:
    """True when the file has a row with `split == "test"` (a row scan only; the name is not checked)."""
    path = Path(path)
    if not path.is_file():
        return False
    with path.open(encoding="utf-8") as f:
        return any('"test"' in line and _row_is_test(_loads(line)) for line in f)


def is_test_set(path_or_rows) -> bool:
    """True when the set is a test set: a path (file name, folder, rows) or an iterable of row dicts."""
    if isinstance(path_or_rows, (str, Path)):
        path = Path(path_or_rows)
        if _name_is_test(path):
            return True
        if not path.is_file():
            return False
        return has_test_rows(path)
    return any(_row_is_test(r) for r in path_or_rows)


def _loads(line):
    try:
        return json.loads(line)
    except ValueError:
        return {}


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True, text=True, timeout=10
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def record(tier: str, set_path, system: str, command: str | None = None) -> dict:
    """Append one line to the ledger and return it."""
    rec = {
        "utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tier": tier,
        "set": str(set_path),
        "sha256": sha256_file(set_path),
        "system": str(system),
        "git_sha": _git_sha(),
        "command": command if command is not None else " ".join(sys.argv),
    }
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def enforce(set_paths, *, release: bool, tier: str, system: str, flag: str = "--tier release") -> list[dict]:
    """Refuse a test set unless `release`; on a permitted run, log it. Return the ledger lines.

    Raises SystemExit with a message (non-zero exit) before any scoring starts.
    """
    tests = []
    for p in dict.fromkeys(str(x) for x in set_paths):
        if is_test_set(p):
            tests.append(p)
    if tests and not release:
        raise SystemExit(
            f"refused: {', '.join(tests)} is a test set. Test sets run only at release ({flag}), not at {tier}."
        )
    return [record("release", p, system) for p in tests]


def enforce_generator(set_paths, *, release: bool, tier: str, system: str, flag: str = "--release") -> list[dict]:
    """Guard for a generator that drops `split == "test"` rows itself: check file and folder names only.

    A mixed-split term file with a non-test name is accepted, because the reader never yields its test rows.
    A set named as a test set is refused unless `release`; a permitted run is logged.
    With `release` the reader keeps the test rows, so a mixed file that holds any is logged too.
    """
    paths = list(dict.fromkeys(str(x) for x in set_paths))
    tests = [p for p in paths if is_test_name(p) or (release and has_test_rows(p))]
    if tests and not release:
        raise SystemExit(
            f"refused: {', '.join(tests)} is a test set. Test sets run only at release ({flag}), not at {tier}."
        )
    return [record("release", p, system) for p in tests]

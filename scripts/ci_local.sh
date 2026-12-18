#!/usr/bin/env bash
# Local merge gate: replaces GitHub Actions while hosted CI is down.
#
# Budget: at most 15 minutes of automated tests per commit. The script runs
# checks on the files that the branch changes, not the whole repository:
#   1. ruff check + ruff format --check on changed Python files
#   2. bandit on changed Python files under engines/ features/ tools/ settings.py
#      (evals/ and training/: report only)
#   3. mypy engines/ settings.py, only when those paths change (2 min cap)
#   4. pytest -n auto on the tests mapped to the changed modules (900 s cap)
#   5. docs checks when docs/backlog.json or Markdown changes
# The full suite runs as a separate nightly job (scripts/nightly_tests.sh) and
# never blocks a merge.
#
# Usage:
#   scripts/ci_local.sh            # compare against origin/main
#   BASE=main scripts/ci_local.sh  # compare against another ref
#   scripts/ci_local.sh --all      # run the full test suite (not the default)
#
# Interpreter: $STARK_DEV_VENV/bin/python (see /mnt/e/code/stark-env.sh), or
# $PYTHON, or python3.

set -uo pipefail

ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT" || exit 2

PY="${PYTHON:-${STARK_DEV_VENV:+$STARK_DEV_VENV/bin/python}}"
PY="${PY:-python3}"
BASE="${BASE:-origin/main}"
PYTEST_TIMEOUT="${PYTEST_TIMEOUT:-900}"
RUN_ALL=0
[ "${1:-}" = "--all" ] && RUN_ALL=1

fail=0
step() { printf '\n==> %s\n' "$*"; }
mark_fail() { echo "FAIL: $*"; fail=1; }

MERGE_BASE="$(git merge-base "$BASE" HEAD 2>/dev/null || echo "$BASE")"
mapfile -t CHANGED < <(
    { git diff --name-only --diff-filter=ACMR "$MERGE_BASE"...HEAD
      git diff --name-only --diff-filter=ACMR
      git diff --name-only --diff-filter=ACMR --cached
      git ls-files --others --exclude-standard; } | sort -u
)
# Test hook: CI_LOCAL_FILES replaces the git file list; CI_LOCAL_PLAN_ONLY=1
# prints the mapped tests and exits before any check runs.
if [ -n "${CI_LOCAL_FILES:-}" ]; then
    mapfile -t CHANGED < <(printf '%s\n' "$CI_LOCAL_FILES")
fi
mapfile -t PY_CHANGED < <(printf '%s\n' "${CHANGED[@]}" | grep -E '\.py$' | grep -vE '^(enforcement/|tools/(agents_md_lint|check_docs)\.py$)' || true)

echo "ci_local: base=$MERGE_BASE  changed=${#CHANGED[@]}  python=${#PY_CHANGED[@]}  interpreter=$PY"
uptime_s() { cut -d. -f1 /proc/uptime 2>/dev/null || date +%s; }
START=$(uptime_s)

if [ "${#PY_CHANGED[@]}" -gt 0 ] && [ "${CI_LOCAL_PLAN_ONLY:-0}" != 1 ]; then
    step "ruff"
    "$PY" -m ruff check "${PY_CHANGED[@]}" || mark_fail ruff-check
    "$PY" -m ruff format --check "${PY_CHANGED[@]}" || mark_fail ruff-format

    mapfile -t BANDIT_FILES < <(printf '%s\n' "${PY_CHANGED[@]}" | grep -E '^(engines/|features/|tools/|settings\.py$)' || true)
    if [ "${#BANDIT_FILES[@]}" -gt 0 ]; then
        step "bandit"
        "$PY" -m bandit -q -s B101,B603,B607 --severity-level medium "${BANDIT_FILES[@]}" || mark_fail bandit
    fi
    # evals/ and training/: report only. They hold 53 older findings (mostly B615, HF loads
    # without a revision; 2026-12-18), which would block any PR that touches those files.
    mapfile -t BANDIT_REPORT < <(printf '%s\n' "${PY_CHANGED[@]}" | grep -E '^(evals/|training/)' || true)
    if [ "${#BANDIT_REPORT[@]}" -gt 0 ]; then
        step "bandit (evals/ training/, report only)"
        "$PY" -m bandit -q -s B101,B603,B607 --severity-level medium "${BANDIT_REPORT[@]}" || echo "bandit: findings above do not fail this gate"
    fi

    if printf '%s\n' "${PY_CHANGED[@]}" | grep -qE '^(engines/|settings\.py$)'; then
        step "mypy engines/ settings.py (120 s cap)"
        timeout 120 "$PY" -m mypy engines/ settings.py || mark_fail mypy
    fi
fi

# --- map changed files to tests -------------------------------------------
declare -A TESTS=()
full_suite=$RUN_ALL
for f in "${CHANGED[@]}"; do
    case "$f" in
        tests/conftest.py|pyproject.toml|settings.py) full_suite=1 ;;
        tests/test_*.py) [ -f "$f" ] && TESTS["$f"]=1 ;;
        evals/*.py|evals/*/*.py)
            # evals modules reach each other through run.py: run every evals test.
            for t in tests/test_evals*.py; do [ -f "$t" ] && TESTS["$t"]=1; done
            ;;&
        *.py)
            mod="${f%.py}"; base="$(basename "$mod")"; dotted="${mod//\//.}"
            for t in tests/test_"${base}"*.py; do [ -f "$t" ] && TESTS["$t"]=1; done
            while IFS= read -r t; do TESTS["$t"]=1; done < <(
                grep -rlE "(^|[^A-Za-z0-9_])(${dotted//./\\.}|from ${dotted%.*} import ${base})([^A-Za-z0-9_]|$)" tests/ --include='test_*.py' 2>/dev/null || true)
            ;;
        displays/*|operator_app/static/*) for t in tests/test_display*.py tests/test_operator*.py; do [ -f "$t" ] && TESTS["$t"]=1; done ;;
        docs/*|*.md) [ -f tests/test_documentation.py ] && TESTS[tests/test_documentation.py]=1 ;;
    esac
done

if [ "${CI_LOCAL_PLAN_ONLY:-0}" = 1 ]; then
    printf 'plan: %s\n' "${!TESTS[@]}" | sort
    exit 0
fi

step "pytest (cap ${PYTEST_TIMEOUT}s)"
if [ "$full_suite" = 1 ]; then
    echo "full suite (conftest/pyproject/settings changed or --all)"
    timeout "$PYTEST_TIMEOUT" "$PY" -m pytest tests/ -q -x -n auto -p no:cacheprovider --timeout 300 || mark_fail pytest
elif [ "${#TESTS[@]}" -gt 0 ]; then
    printf '  %s\n' "${!TESTS[@]}"
    timeout "$PYTEST_TIMEOUT" "$PY" -m pytest "${!TESTS[@]}" -q -x -n auto -p no:cacheprovider --timeout 300 || mark_fail pytest
else
    echo "no mapped tests"
fi

if printf '%s\n' "${CHANGED[@]}" | grep -qE '^docs/backlog\.(json|md)$'; then
    step "backlog render checks"
    "$PY" tools/render_backlog.py validate && "$PY" tools/render_backlog.py render --check && "$PY" tools/render_backlog.py check-links || mark_fail backlog
fi

ELAPSED=$(( $(uptime_s) - START ))
echo
if [ "$fail" = 0 ]; then
    echo "ci_local: PASS in ${ELAPSED}s (base ${MERGE_BASE:0:9}, head $(git rev-parse --short HEAD))"
else
    echo "ci_local: FAIL in ${ELAPSED}s"
fi
exit "$fail"

"""LLM judge client. Calls Gemini through the agy CLI, with codex and claude as cross-checks.

All calls use an argv list (no shell) and an empty temp working dir.
Results are cached by content hash and every call is logged to JSONL.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess  # nosec B404
import tempfile
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

AGY_BIN = os.environ.get("STARK_LLM_JUDGE_AGY", "/home/wbell/.local/bin/agy")

# alias -> (backend, model id). agy dropped the "4" from its Gemini ids on 2026-12-18 (the old ids are
# refused); judge_calibration.check_judges asks for a new calibration when the id changes.
ALIASES: dict[str, tuple[str, str]] = {
    "hydrogen": ("agy", "Gemini Hydrogen (Medium)"),
    "hydrogen-low": ("agy", "Gemini Hydrogen (Low)"),
    "hydrogen-high": ("agy", "Gemini Hydrogen (High)"),
    "neon": ("agy", "Gemini Neon (Medium)"),
    "neon-low": ("agy", "Gemini Neon (Low)"),
    "neon-high": ("agy", "Gemini Neon (High)"),
    "neon-xhigh": ("agy", "Gemini Neon (XHigh)"),
    "codex": ("codex", ""),
    # codex ids are "<model>:<reasoning effort>"; the effort goes to `-c model_reasoning_effort`.
    "terra": ("codex", "gpt-6.1-terra:medium"),
    "terra-high": ("codex", "gpt-6.1-terra:high"),
    "claude": ("claude", ""),
}

_RETRIES = 3
_BACKOFF = 2.0
_SEM = threading.Semaphore(int(os.environ.get("STARK_LLM_JUDGE_CONCURRENCY", "4")))
_LOG_LOCK = threading.Lock()


class JudgeError(RuntimeError):
    """The CLI failed or returned unusable output after all retries."""


def cache_dir() -> Path:
    return Path(os.environ.get("STARK_LLM_JUDGE_CACHE", "/mnt/e/cache/llm_judge"))


def log_path() -> Path:
    return Path(os.environ.get("STARK_LLM_JUDGE_LOG", "/mnt/e/logs/llm_judge.jsonl"))


def resolve_model(model: str) -> tuple[str, str]:
    """Map an alias to (backend, model id). Unknown names pass through as agy ids."""
    if model in ALIASES:
        backend, mid = ALIASES[model]
    elif model.startswith("Gemini"):
        backend, mid = "agy", model
    else:
        raise ValueError(f"unknown model alias: {model!r}")
    env = os.environ.get(f"STARK_LLM_JUDGE_{model.upper().replace('-', '_')}_MODEL")
    return backend, env or mid


def default_model() -> str:
    return os.environ.get("STARK_LLM_JUDGE_MODEL", "hydrogen")


def cache_key(backend: str, model_id: str, prompt: str, schema: dict) -> str:
    blob = json.dumps([backend, model_id, prompt, schema], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


def _cache_get(key: str) -> dict | None:
    p = cache_dir() / f"{key}.json"
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def _cache_put(key: str, value: dict) -> None:
    d = cache_dir()
    d.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
    with os.fdopen(fd, "w") as fh:
        json.dump(value, fh, ensure_ascii=False)
    os.replace(tmp, d / f"{key}.json")


def _log(entry: dict) -> None:
    entry = {"ts": datetime.now(UTC).isoformat(), **entry}
    p = log_path()
    with _LOG_LOCK:
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def summarize_log() -> dict[str, dict[str, Any]]:
    """Per model: calls, cache hits, hit rate, errors and total tokens."""
    out: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"calls": 0, "hits": 0, "errors": 0, "tokens": 0, "hit_rate": 0.0}
    )
    try:
        lines = log_path().read_text().splitlines()
    except OSError:
        return {}
    for line in lines:
        try:
            e = json.loads(line)
        except ValueError:
            continue
        s = out[e.get("model", "?")]
        s["calls"] += 1
        s["hits"] += bool(e.get("cache_hit"))
        s["errors"] += e.get("status") not in ("SUCCESS", "CACHED")
        s["tokens"] += int(e.get("tokens") or 0)
    for s in out.values():
        s["hit_rate"] = s["hits"] / s["calls"] if s["calls"] else 0.0
    return dict(out)


def strict_schema(schema: Any) -> Any:
    """Return a copy that satisfies the OpenAI strict mode used by codex.

    Every object lists all its properties as required and forbids extra keys.
    """
    if isinstance(schema, list):
        return [strict_schema(x) for x in schema]
    if not isinstance(schema, dict):
        return schema
    out = {k: strict_schema(v) for k, v in schema.items()}
    if out.get("type") == "object" and isinstance(out.get("properties"), dict):
        out["required"] = list(out["properties"])
        out["additionalProperties"] = False
    return out


def _build_argv(
    backend: str,
    model_id: str,
    prompt: str,
    schema_path: Path,
    out_path: Path,
    add_dirs: Sequence[Path] = (),
) -> list[str]:
    if backend == "agy":
        # --sandbox blocks writes. --mode plan makes agy write plan files, so it is not used.
        argv = [AGY_BIN, "-p", prompt, "--model", model_id, "--output-format", "json",
                "--sandbox", "--json-schema", str(schema_path)]  # fmt: skip
        for d in add_dirs:  # audio folders the model may read
            argv += ["--add-dir", str(d)]
        return argv
    if add_dirs:
        raise ValueError(f"add_dirs is only supported for agy, not {backend}")
    if backend == "codex":
        argv = ["codex", "exec", "--skip-git-repo-check", "--ephemeral", "-s", "read-only", "--json",
                "--output-schema", str(schema_path), "-o", str(out_path)]  # fmt: skip
        model_id, _, effort = model_id.partition(":")
        if model_id:
            argv += ["-m", model_id]
        if effort:
            argv += ["-c", f'model_reasoning_effort="{effort}"']
        return [*argv, prompt]
    if backend == "claude":
        argv = ["claude", "-p", prompt, "--output-format", "json", "--no-session-persistence",
                "--json-schema", json.dumps(json.loads(schema_path.read_text())),
                "--disallowedTools", "Bash", "Edit", "Write"]  # fmt: skip
        if model_id:
            argv += ["--model", model_id]
        return argv
    raise ValueError(backend)


def _codex_tokens(stdout: str) -> int:
    """Sum input and output tokens of the `turn.completed` events in `codex exec --json` output."""
    total = 0
    for line in stdout.splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if isinstance(e, dict) and e.get("type") == "turn.completed":
            u = e.get("usage") or {}
            total += int(u.get("input_tokens") or 0) + int(u.get("output_tokens") or 0)
    return total


def _extract(backend: str, stdout: str, out_path: Path) -> tuple[Any, dict]:
    """Return (payload, meta). Raise ValueError on a failed or unparsable call."""
    if backend == "codex":
        text = out_path.read_text() if out_path.exists() else stdout
        return json.loads(text), {"tokens": _codex_tokens(stdout)}
    env = json.loads(stdout)
    if backend == "agy":
        if env.get("status") != "SUCCESS":
            raise ValueError(f"agy status {env.get('status')}: {env.get('error')}")
        usage = env.get("usage") or {}
        meta = {"tokens": usage.get("total_tokens", 0)}
        if isinstance(env.get("structured_output"), dict):
            return env["structured_output"], meta
        return json.loads(env["response"]), meta
    # claude
    if env.get("is_error"):
        raise ValueError(f"claude error: {env.get('result')}")
    usage = env.get("usage") or {}
    meta = {"tokens": usage.get("input_tokens", 0) + usage.get("output_tokens", 0)}
    if isinstance(env.get("structured_output"), dict):
        return env["structured_output"], meta
    return json.loads(env["result"]), meta


def _validate(payload: Any, schema: dict) -> None:
    if not isinstance(payload, dict):
        raise ValueError("response is not a JSON object")
    missing = [k for k in schema.get("required", []) if k not in payload]
    if missing:
        raise ValueError(f"missing required keys: {missing}")


def complete_json(
    model: str,
    prompt: str,
    schema: dict,
    *,
    timeout: float = 300.0,
    cache: bool = True,
    add_dirs: Sequence[Path] = (),
    cache_salt: str = "",
) -> dict:
    """Run one judge call and return the parsed, validated JSON object.

    `add_dirs` (agy only) lets the model read files, for example audio clips.
    Give a `cache_salt` that changes with the file content (for example a hash
    of the audio), because the prompt text alone does not identify the files.
    """
    backend, model_id = resolve_model(model)
    key = cache_key(backend, model_id or backend, prompt + (f"\n#salt:{cache_salt}" if cache_salt else ""), schema)
    name = model_id or backend
    if cache and (hit := _cache_get(key)) is not None:
        _log({"model": name, "key": key, "cache_hit": True, "duration": 0, "tokens": 0, "status": "CACHED"})
        return hit
    last: Exception | None = None
    for attempt in range(_RETRIES):
        if attempt:
            time.sleep(_BACKOFF**attempt)
        t0 = time.monotonic()
        status, tokens = "ERROR", 0
        try:
            with tempfile.TemporaryDirectory(prefix="llm_judge_") as cwd:
                sp, op = Path(cwd, "schema.json"), Path(cwd, "out.json")
                sp.write_text(json.dumps(strict_schema(schema) if backend == "codex" else schema))
                argv = _build_argv(backend, model_id, prompt, sp, op, add_dirs)
                with _SEM:
                    proc = subprocess.run(  # nosec B603
                        argv, cwd=cwd, capture_output=True, text=True, timeout=timeout, check=False,
                        stdin=subprocess.DEVNULL,  # codex waits on an open stdin pipe
                    )  # fmt: skip
                if proc.returncode != 0 and backend != "agy":
                    raise ValueError(f"exit {proc.returncode}: {proc.stderr[:200]}")
                payload, meta = _extract(backend, proc.stdout, op)
            tokens = meta["tokens"]
            _validate(payload, schema)
            status = "SUCCESS"
            if cache:
                _cache_put(key, payload)
            return payload
        except subprocess.TimeoutExpired as exc:
            status, last = "TIMEOUT", exc
        except (ValueError, KeyError, OSError) as exc:
            last = exc
        finally:
            _log({"model": name, "key": key, "cache_hit": False,
                  "duration": round(time.monotonic() - t0, 3), "tokens": tokens,
                  "status": status})  # fmt: skip
    raise JudgeError(f"{name}: failed after {_RETRIES} attempts: {last}")


def batch_json(
    model: str,
    items: Sequence[Any],
    build_prompt: Callable[[Sequence[Any]], str],
    schema: dict,
    batch_size: int = 25,
    max_workers: int = 4,
    *,
    timeout: float = 300.0,
    cache: bool = True,
) -> list[Any]:
    """Judge many items with few calls. Returns one result per item, in input order.

    `schema` describes the per-batch object. It must have a "results" array property.
    The reply must hold exactly one result per item. A failed batch is split in half.
    """

    def run(chunk: Sequence[Any]) -> list[Any]:
        try:
            out = complete_json(model, build_prompt(chunk), schema, timeout=timeout, cache=cache)
            results = out.get("results")
            if not isinstance(results, list) or len(results) != len(chunk):
                raise JudgeError(f"expected {len(chunk)} results")
            return results
        except JudgeError:
            if len(chunk) <= 1:
                raise
            mid = len(chunk) // 2
            return run(chunk[:mid]) + run(chunk[mid:])

    chunks = [items[i : i + batch_size] for i in range(0, len(items), batch_size)]
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        parts = list(pool.map(run, chunks))
    return [r for part in parts for r in part]

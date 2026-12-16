# LLM judges

`evals/llm.py` is the one client for all model-based evaluation. No human
evaluation is used.

## Models

| Alias | Backend and model |
| --- | --- |
| `hydrogen`, `hydrogen-low`, `hydrogen-high` | `agy`, Gemini 4 Hydrogen (Medium, Low, High). Preferred for cost. |
| `neon`, `neon-low`, `neon-high` | `agy`, Gemini 4 Neon. |
| `codex`, `claude` | Cross-check CLIs. Use on small samples to find judge bias. |

Set `STARK_LLM_JUDGE_<ALIAS>_MODEL` (for example `STARK_LLM_JUDGE_HYDROGEN_MODEL`)
to change a model id. `STARK_LLM_JUDGE_MODEL` sets the default alias.

## Use

```python
from evals.llm import complete_json, batch_json

schema = {"type": "object", "properties": {"score": {"type": "integer"}}, "required": ["score"]}
complete_json("hydrogen", "Rate this line 1-5: ...", schema)

# Many items per call. Each `agy` call has about 10k tokens of fixed overhead.
schema = {"type": "object", "properties": {"results": {"type": "array"}}, "required": ["results"]}
batch_json("hydrogen", items, lambda chunk: build_prompt(chunk), schema, batch_size=25)
```

`batch_json` returns one result per item, in order. It needs exactly one
result per item. A failed batch is split in half and retried.

## Behavior

- Calls run in an empty temp directory with `--sandbox`. `--mode plan` is not used: it makes agy write plan files.
- Each call retries up to 3 times with backoff on ERROR, timeout or invalid JSON.
- Cache: `$STARK_LLM_JUDGE_CACHE` (default `/mnt/e/cache/llm_judge`). Key is sha256 of backend, model id, prompt and schema.
- Log: `$STARK_LLM_JUDGE_LOG` (default `/mnt/e/logs/llm_judge.jsonl`). Call `summarize_log()` for counts, hit rate and tokens per model.
- `STARK_LLM_JUDGE_CONCURRENCY` caps parallel CLI calls (default 4).
- Smoke test: `python -m evals.smoke_llm hydrogen neon`. It makes real calls.

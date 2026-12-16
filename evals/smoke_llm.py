"""Manual smoke test. Makes one real call per model. Not run in CI."""

import sys
import time

from evals.llm import complete_json

SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "integer"}},
    "required": ["answer"],
}


def main(models: list[str]) -> None:
    for m in models or ["hydrogen-low", "neon-low"]:
        t0 = time.monotonic()
        out = complete_json(m, "What is 2+3? Reply as JSON.", SCHEMA, cache=False)
        print(f"{m}: {out} ({time.monotonic() - t0:.1f}s)")


if __name__ == "__main__":
    main(sys.argv[1:])

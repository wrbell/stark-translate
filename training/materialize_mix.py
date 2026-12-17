"""Check the SFT mix manifest and write the sampled verse file for `train_gemma4.py`.

    python -m training.materialize_mix --mix training/configs/sft_v3_mix.json --out-dir RUN/data

The trainer reads the sermon and glossary files as they are. The verse file has about
237k rows, so this step samples it (``rows`` and ``sample_seed`` of the manifest).
Steps, each one fatal on a fault:
  1. The sha256 of every component file must match the manifest.
  2. Every component in ``guard.require_approved`` passes the strict two-judge check
     (``training.label_approval``) against its sidecar records.
  3. The verse rows are sampled with ``random.Random(sample_seed)`` and written in file order.
Stdout is one JSON line: the paths and the row counts. The module loads no model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

from training import label_approval as la


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def sample_rows(rows: list[dict], n: int, seed: int) -> list[dict]:
    """Return ``n`` rows chosen with a fixed seed, in the original order."""
    if n > len(rows):
        raise ValueError(f"asked for {n} rows, only {len(rows)} exist")
    keep = sorted(random.Random(seed).sample(range(len(rows)), n))
    return [rows[i] for i in keep]


def materialize(mix_path: Path, out_dir: Path) -> dict:
    mix = json.loads(mix_path.read_text(encoding="utf-8"))
    need_approval = set(mix.get("guard", {}).get("require_approved", []))
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict = {"mix": str(mix_path), "components": {}}
    for comp in mix["components"]:
        name, path = comp["name"], Path(comp["path"])
        if not path.exists():
            raise FileNotFoundError(f"{name}: {path} does not exist")
        digest = sha256_file(path)
        if digest != comp["sha256"]:
            raise ValueError(f"{name}: sha256 {digest} differs from the manifest {comp['sha256']}")
        rows = read_jsonl(path)
        if name in need_approval:
            records = la.load_records(comp["records"]) if comp.get("records") else None
            la.validate_rows(rows, records)
        info: dict = {"path": str(path), "rows": len(rows), "approved_checked": name in need_approval}
        if comp["rows"] != "all":
            sampled = sample_rows(rows, int(comp["rows"]), int(comp.get("sample_seed", mix.get("seed", 42))))
            dest = out_dir / f"{name}.sampled.jsonl"
            dest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sampled), encoding="utf-8")
            info.update(path=str(dest), rows=len(sampled), sampled_from=len(rows))
        result["components"][name] = info
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mix", type=Path, default=Path("training/configs/sft_v3_mix.json"))
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    try:
        result = materialize(a.mix, a.out_dir)
    except (OSError, ValueError, KeyError) as exc:
        print(f"materialize_mix: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

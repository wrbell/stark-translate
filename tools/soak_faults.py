#!/usr/bin/env python3
"""FAULTS parser for scripts/cuda/soak_replay.sh (backlog soak-2h-replay).

Syntax: items separated by ``;``. Minutes count from the replay start.

  llama_kill@<min>:<restart_after_s>       SIGKILL llama-server at minute <min>, restart it after <s> s
  ws_clients=<N>[,slow][,stall][,drop@<min>:<s>]   N display clients; ``slow`` makes the last one read slowly;
                                           ``stall`` makes the last one connect and never read (tiny
                                           receive buffer, so the server sees real backpressure);
                                           ``drop@`` closes ALL clients at minute <min> and holds them
                                           off for <s> s; ``drop1@`` closes only client 0.

Example: ``llama_kill@30:20;ws_clients=3,slow,drop@60:30``. An empty string means no faults.

CLI: ``python tools/soak_faults.py "<spec>"`` prints one shell-readable line per fault
(``llama_kill <min> <s>`` and ``ws_clients <n> <slow 0|1> <drop MIN:S or -> <scope all|first> <stall 0|1>``).
Exit 2 and a message on stderr for a bad spec. Standard library only.
"""

from __future__ import annotations

import sys
from typing import Any


def _pair(text: str, what: str) -> tuple[float, float]:
    try:
        a, b = text.split(":")
        first, second = float(a), float(b)
    except ValueError as exc:
        raise ValueError(f"bad {what} '{text}': want <min>:<seconds>") from exc
    if first < 0 or second < 0:
        raise ValueError(f"bad {what} '{text}': negative value")
    return first, second


def parse_faults(spec: str) -> dict[str, Any]:
    """Return {"llama_kills": [...], "ws_clients": dict | None}. Raise ValueError on a bad spec."""
    kills: list[dict[str, float]] = []
    ws: dict[str, Any] | None = None
    for item in (p.strip() for p in (spec or "").split(";")):
        if not item:
            continue
        if item.startswith("llama_kill@"):
            minute, restart = _pair(item[len("llama_kill@") :], "llama_kill")
            kills.append({"minute": minute, "restart_after_s": restart})
        elif item.startswith("ws_clients="):
            if ws is not None:
                raise ValueError("ws_clients given twice")
            parts = item[len("ws_clients=") :].split(",")
            try:
                n = int(parts[0])
            except ValueError as exc:
                raise ValueError(f"bad ws_clients count '{parts[0]}'") from exc
            if n < 1:
                raise ValueError("ws_clients count must be at least 1")
            ws = {"n": n, "slow": False, "stall": False, "drop": None}
            for opt in parts[1:]:
                if opt == "slow":
                    ws["slow"] = True
                elif opt == "stall":
                    ws["stall"] = True
                elif opt.startswith(("drop@", "drop1@")):
                    scope = "first" if opt.startswith("drop1@") else "all"
                    minute, secs = _pair(opt.split("@", 1)[1], "drop")
                    ws["drop"] = {"minute": minute, "seconds": secs, "scope": scope}
                else:
                    raise ValueError(f"unknown ws_clients option '{opt}'")
        else:
            raise ValueError(f"unknown fault '{item}'")
    kills.sort(key=lambda k: k["minute"])
    return {"llama_kills": kills, "ws_clients": ws}


def _num(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else repr(float(x))


def shell_lines(parsed: dict[str, Any]) -> list[str]:
    lines = [f"llama_kill {_num(k['minute'])} {_num(k['restart_after_s'])}" for k in parsed["llama_kills"]]
    ws = parsed["ws_clients"]
    if ws:
        d = ws["drop"]
        drop = f"{_num(d['minute'])}:{_num(d['seconds'])}" if d else "-"
        lines.append(f"ws_clients {ws['n']} {int(ws['slow'])} {drop} {d['scope'] if d else 'all'} {int(ws['stall'])}")
    return lines


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        parsed = parse_faults(args[0])
    except ValueError as exc:
        print(f"FAULTS error: {exc}", file=sys.stderr)
        return 2
    for line in shell_lines(parsed):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

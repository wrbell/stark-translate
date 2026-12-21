#!/usr/bin/env python3
"""Display clients for the soak fault runs (backlog soak-2h-replay).

Connects N WebSocket clients to the pipeline (dry_run_ab.py --ws-port) and logs every received
message, one JSONL line each, with the receive epoch. One file per client:
OUT/ws_clients/client_<i>.jsonl. The clients never send a message.

Lines: {"ev":"connect"|"disconnect"|"connect_fail"|"msg"|"stop", "epoch":..., ...}. A "msg" line
carries type, event_id, chunk_id, stage, utterance_id and bytes. A "translation" line also carries
en_len, es_len, es_empty, translation_error and es_head (first 24 chars of spanish_a). The clients retry the connect
until the pipeline's server is up, and stop cleanly on SIGTERM or SIGINT.

  --slow-client [S]   the last client sleeps S s (default 2) after each message read
  --stall-client      the last client connects (receive buffer 4 KiB) and never reads, so the server
                      sees real backpressure; the log shows the close code when the server evicts it
  --drop-at MIN:S     close the connection at minute MIN (from --t0) and stay away S seconds
  --drop-scope        all (default) or first
"""

from __future__ import annotations

import argparse
import asyncio
import json
import signal
import socket
import time
from pathlib import Path
from typing import Any

import websockets


def _pair(text: str) -> tuple[float, float]:
    a, b = text.split(":")
    return float(a), float(b)


def caption_fields(data: dict[str, Any]) -> dict[str, Any]:
    """Caption facts of one translation message, so a fault soak can show what a display received."""
    if data.get("type") != "translation":
        return {}
    en, es = data.get("english") or "", data.get("spanish_a") or ""
    return {
        "en_len": len(en),
        "es_len": len(es),
        "es_empty": not es.strip(),
        "translation_error": data.get("translation_error"),
        "es_head": es[:24],
    }


class Client:
    def __init__(
        self, idx: int, url: str, path: Path, slow_s: float, backoff: float, t0: float, drop, stop, stall: bool = False
    ):
        self.idx, self.url, self.slow_s, self.backoff = idx, url, slow_s, backoff
        self.t0, self.drop, self.stop = t0, drop, stop
        self.stall = stall
        self._fh = open(path, "w", buffering=1)
        self._hold_until = 0.0
        self._ws: Any = None

    def log(self, **rec: Any) -> None:
        rec["epoch"] = round(time.time(), 3)
        self._fh.write(json.dumps(rec) + "\n")

    async def _drop_task(self) -> None:
        minute, secs = self.drop
        await asyncio.sleep(max(0.0, self.t0 + minute * 60 - time.time()))
        self._hold_until = time.time() + secs
        self.log(ev="drop", hold_s=secs)
        if self._ws is not None:
            await self._ws.close()

    async def _read(self, ws: Any) -> None:
        async for raw in ws:
            rec: dict[str, Any] = {"ev": "msg", "bytes": len(raw)}
            try:
                data = json.loads(raw)
                if isinstance(data, dict):
                    for k in ("type", "event_id", "chunk_id", "stage", "utterance_id"):
                        if k in data:
                            rec[k] = data[k]
                    rec.update(caption_fields(data))
            except (ValueError, TypeError):
                rec["type"] = "unparsed"
            self.log(**rec)
            if self.slow_s > 0:
                await asyncio.sleep(self.slow_s)

    async def run(self) -> None:
        self.log(ev="start", client=self.idx, slow_s=self.slow_s, stall=self.stall)
        dropper = asyncio.create_task(self._drop_task()) if self.drop else None
        try:
            while not self.stop.is_set():
                wait = self._hold_until - time.time()
                if wait > 0:
                    await self._sleep(wait)
                    continue
                try:
                    kw: dict[str, Any] = {}
                    if self.stall:
                        kw["sock"] = await self._stall_socket()
                    async with websockets.connect(
                        self.url, ping_interval=None, open_timeout=5, max_size=None, **kw
                    ) as ws:
                        self._ws = ws
                        self.log(ev="connect")
                        if self.stall:
                            # Never read: the kernel buffers fill, then the server's send blocks.
                            reader = asyncio.create_task(ws.wait_closed())
                        else:
                            reader = asyncio.create_task(self._read(ws))
                        stopper = asyncio.create_task(self.stop.wait())
                        await asyncio.wait({reader, stopper}, return_when=asyncio.FIRST_COMPLETED)
                        stopper.cancel()
                        reader.cancel()
                        if self.stop.is_set():
                            await ws.close()
                        self.log(ev="disconnect", code=getattr(ws, "close_code", None))
                except (TimeoutError, OSError, websockets.WebSocketException) as exc:
                    self.log(ev="connect_fail", error=type(exc).__name__)
                finally:
                    self._ws = None
                await self._sleep(self.backoff)
        finally:
            if dropper:
                dropper.cancel()
            self.log(ev="stop")
            self._fh.close()

    async def _stall_socket(self) -> socket.socket:
        """A connected socket with a tiny receive buffer (set before connect so the window stays small)."""
        host, port = self.url[len("ws://") :].rsplit(":", 1)
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        sock.setblocking(False)
        await asyncio.get_running_loop().sock_connect(sock, (host, int(port)))
        return sock

    async def _sleep(self, seconds: float) -> None:
        try:
            await asyncio.wait_for(self.stop.wait(), timeout=seconds)
        except TimeoutError:
            pass


async def run_clients(args: argparse.Namespace) -> None:
    out = Path(args.out) / "ws_clients"
    out.mkdir(parents=True, exist_ok=True)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)
    drop = _pair(args.drop_at) if args.drop_at else None
    t0 = args.t0 if args.t0 else time.time()
    url = f"ws://{args.host}:{args.port}"
    clients = []
    for i in range(args.clients):
        slow = args.slow_client if (args.slow_client and i == args.clients - 1) else 0.0
        d = drop if (drop and (args.drop_scope == "all" or i == 0)) else None
        stall = bool(args.stall_client and i == args.clients - 1)
        clients.append(Client(i, url, out / f"client_{i}.jsonl", slow, args.reconnect_backoff, t0, d, stop, stall))
    tasks = [asyncio.create_task(c.run()) for c in clients]
    if args.duration:
        loop.call_later(args.duration, stop.set)
    await asyncio.gather(*tasks)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="OUT directory; files go to OUT/ws_clients/")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8865)
    p.add_argument("--clients", type=int, default=1)
    p.add_argument("--slow-client", nargs="?", type=float, const=2.0, default=0.0, metavar="S")
    p.add_argument("--stall-client", action="store_true")
    p.add_argument("--drop-at", metavar="MIN:S")
    p.add_argument("--drop-scope", choices=("all", "first"), default="all")
    p.add_argument("--reconnect-backoff", type=float, default=1.0, metavar="S")
    p.add_argument("--t0", type=float, default=0.0, help="epoch of the replay start (default: now)")
    p.add_argument("--duration", type=float, default=0.0, help="stop after S seconds (0 = until SIGTERM)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.clients < 1:
        raise SystemExit("--clients must be at least 1")
    asyncio.run(run_clients(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

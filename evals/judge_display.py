"""Capture and judge reconstructed caption displays with calibrated judges."""

from __future__ import annotations

import argparse
import asyncio
import functools
import hashlib
import http.server
import importlib.metadata
import json
import shutil
import tempfile
import threading
from pathlib import Path
from urllib.parse import urlencode

from evals import display_replay, judge_calibration, llm

JUDGES = ("hydrogen", "neon-high")
CRITERIA = ("readability_at_distance", "line_stability", "distraction_from_updates", "offline_marker")
RUBRIC = (
    "Rate readability at distance, line stability, distraction from updates, and the offline marker. "
    "For each criterion use 1 (poor) to 5 (excellent) and give a specific reason. "
    "For the offline marker, use score null if no marker is shown. "
    "Screenshots are in chronological filename order; infer changes only from these images."
)
ITEM = {
    "type": "object",
    "required": ["score", "reason"],
    "properties": {"score": {"type": ["integer", "null"], "minimum": 1, "maximum": 5}, "reason": {"type": "string"}},
}
SCHEMA = {"type": "object", "required": list(CRITERIA), "properties": {key: ITEM for key in CRITERIA}}
PAIR_SCHEMA = {
    "type": "object",
    "required": ["verdict", "reason"],
    "properties": {"verdict": {"type": "string", "enum": ["A", "B", "tie"]}, "reason": {"type": "string"}},
}
PAGES = {"audience": "audience_display.html", "phone": "mobile_display.html"}


def validate_rubric(result: dict) -> None:
    if not isinstance(result, dict) or set(result) != set(CRITERIA):
        raise ValueError("invalid rubric criteria")
    for key, value in result.items():
        if not isinstance(value, dict) or set(value) != {"score", "reason"}:
            raise ValueError(f"invalid rubric entry: {key}")
        score = value["score"]
        if not (score is None and key == "offline_marker") and (type(score) is not int or not 1 <= score <= 5):
            raise ValueError(f"invalid score: {key}")
        if not isinstance(value["reason"], str) or not value["reason"].strip():
            raise ValueError(f"missing reason: {key}")


def aggregate_pair(first: str, swapped: str) -> float:
    if first not in ("A", "B", "tie") or swapped not in ("A", "B", "tie"):
        raise ValueError("invalid pairwise verdict")
    return ((0.5 if first == "tie" else float(first == "A")) + (0.5 if swapped == "tie" else float(swapped == "B"))) / 2


def require_calibration() -> None:
    problems = judge_calibration.check_judges(JUDGES)
    if problems:
        raise RuntimeError("judge calibration: " + "; ".join(problems))


def _hash_images(folder: Path) -> str:
    digest = hashlib.sha256()
    for image in sorted(folder.rglob("*.png")):
        digest.update(str(image.relative_to(folder)).encode())
        digest.update(image.read_bytes())
    return digest.hexdigest()


async def capture(
    replay: display_replay.Replay,
    display: str,
    output: Path,
    *,
    config: dict | None = None,
    speed: float = 1,
    interval: float = 1,
    info: dict | None = None,
) -> None:
    # Browser and websocket dependencies are loaded only for capture.
    from playwright.async_api import async_playwright
    from websockets.asyncio.server import serve

    if speed <= 0 or interval <= 0:
        raise ValueError("speed and interval must be positive")
    config = config or {}
    page_name = config.get("page", PAGES[display])
    if page_name not in PAGES.values():
        raise ValueError("config page must be an audience or phone display")
    query = config.get("query", {})
    if not isinstance(query, dict) or "port" in query:
        raise ValueError("config query must be an object without port")
    output.mkdir(parents=True, exist_ok=False)
    displays = Path(__file__).resolve().parents[1] / "displays"
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(displays))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    connected = asyncio.Event()
    finished = asyncio.Event()

    async def send(socket):
        connected.set()
        try:
            await display_replay.send_events(socket, replay, speed)
        finally:
            finished.set()
        await socket.wait_closed()

    try:
        async with serve(send, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            url = f"http://127.0.0.1:{httpd.server_port}/{page_name}?{urlencode({**query, 'port': port})}"
            async with async_playwright() as playwright:
                browser = await playwright.chromium.launch()
                try:
                    if info is not None:
                        info["chromium_version"] = getattr(browser, "version", None)
                    size = (
                        {"width": 390, "height": 844} if page_name == PAGES["phone"] else {"width": 1280, "height": 720}
                    )
                    page = await browser.new_page(viewport=size, device_scale_factor=1)
                    await page.goto(url)
                    await asyncio.wait_for(connected.wait(), 15)
                    count = 0
                    while True:
                        await page.screenshot(path=str(output / f"{count:05d}.png"))
                        count += 1
                        if finished.is_set():
                            break
                        await asyncio.sleep(interval)
                finally:
                    await browser.close()
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join()


def judge(folder: Path, model: str) -> dict:
    prompt = f"{RUBRIC}\nRead all PNG files in {folder.resolve()}. Return the requested JSON."
    result = llm.complete_json(model, prompt, SCHEMA, add_dirs=[folder.resolve()], cache_salt=_hash_images(folder))
    validate_rubric(result)
    return result


def compare(first: Path, second: Path, model: str) -> dict:
    verdicts = []
    for swapped in (False, True):
        with tempfile.TemporaryDirectory(prefix="display_judge_") as tmp:
            root = Path(tmp)
            a, b = (second, first) if swapped else (first, second)
            shutil.copytree(a, root / "A")
            shutil.copytree(b, root / "B")
            prompt = (
                f"{RUBRIC}\nCompare the image sequences in {root}/A and {root}/B. "
                "Choose A, B, or tie for overall display quality. Give a reason."
            )
            result = llm.complete_json(model, prompt, PAIR_SCHEMA, add_dirs=[root], cache_salt=_hash_images(root))
            if (
                result.get("verdict") not in ("A", "B", "tie")
                or not isinstance(result.get("reason"), str)
                or not result["reason"].strip()
            ):
                raise ValueError("invalid pairwise response")
            verdicts.append(result)
    return {"orders": verdicts, "first_win_rate": aggregate_pair(verdicts[0]["verdict"], verdicts[1]["verdict"])}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True)
    parser.add_argument("--display", choices=PAGES, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--metrics-dir", type=Path, default=Path("metrics"))
    parser.add_argument("--compare", type=Path, help="JSON file with page and query for the second display")
    parser.add_argument("--speed", type=float, default=1)
    parser.add_argument("--interval", type=float, default=1)
    parser.add_argument(
        "--capture-only", action="store_true", help="capture screenshots and a manifest; no calibration, no judges"
    )
    args = parser.parse_args(argv)
    if not args.capture_only:
        require_calibration()
    replay = display_replay.load_session(args.session, args.metrics_dir)
    config = json.loads(args.compare.read_text()) if args.compare else None
    args.out.mkdir(parents=True, exist_ok=True)
    first, second = args.out / "primary", args.out / "comparison"
    info: dict = {}
    asyncio.run(capture(replay, args.display, first, speed=args.speed, interval=args.interval, info=info))
    if config is not None:
        asyncio.run(capture(replay, args.display, second, config=config, speed=args.speed, interval=args.interval))
    if args.capture_only:
        try:
            playwright_version = importlib.metadata.version("playwright")
        except importlib.metadata.PackageNotFoundError:
            playwright_version = None
        manifest = {
            "session": args.session,
            "display": args.display,
            "page": PAGES[args.display],
            "query": {},
            "comparison": {"page": config.get("page"), "query": config.get("query", {})} if config else None,
            "speed": args.speed,
            "interval_seconds": args.interval,
            "image_count": len(list(args.out.rglob("*.png"))),
            "images_sha256": _hash_images(first),
            "comparison_images_sha256": _hash_images(second) if config is not None else None,
            "playwright_version": playwright_version,
            "chromium_version": info.get("chromium_version"),
        }
        (args.out / "capture_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        return 0
    results = {
        "session": args.session,
        "display": args.display,
        "speed": args.speed,
        "interval_seconds": args.interval,
        "metrics": display_replay.metrics(replay),
        "recorded_display_ack_count": replay.display_ack_count,
        "judges": {},
    }
    for model in JUDGES:
        results["judges"][model] = {"primary": judge(first, model)}
        if config is not None:
            results["judges"][model].update(
                {"comparison": judge(second, model), "pairwise": compare(first, second, model)}
            )
    (args.out / "report.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

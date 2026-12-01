"""Record the dashboard of a running demo into docs/img/demo.gif (+ .mp4).

    uv run openfleet demo --no-browser --speed 3 &      # in another terminal
    uv run --with playwright python scripts/record_demo.py --url http://localhost:8000

Uses a system Chromium if available (no browser download needed).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--width", type=int, default=1600)
    ap.add_argument("--height", type=int, default=900)
    ap.add_argument("--robot", default="AMR-02")
    ap.add_argument("--warmup", type=float, default=20.0, help="seconds to wait before recording")
    ap.add_argument("--out", default=str(ROOT / "docs" / "img" / "demo"))
    a = ap.parse_args()
    from playwright.sync_api import sync_playwright

    chromium = shutil.which("chromium") or shutil.which("chromium-browser") or shutil.which("google-chrome")
    frames = Path(tempfile.mkdtemp(prefix="ofa-frames-"))
    with sync_playwright() as p:
        browser = (
            p.chromium.launch(executable_path=chromium, args=["--no-sandbox"])
            if chromium
            else p.chromium.launch()
        )
        page = browser.new_page(viewport={"width": a.width, "height": a.height}, device_scale_factor=1)
        page.goto(a.url)
        page.wait_for_timeout(a.warmup * 1000)
        try:
            page.get_by_text(a.robot, exact=True).first.click(timeout=3000)
        except Exception:
            pass
        n = int(a.seconds * a.fps)
        t0 = time.time()
        for i in range(n):
            page.screenshot(path=str(frames / f"f{i:04d}.png"))
            delay = t0 + (i + 1) / a.fps - time.time()
            if delay > 0:
                time.sleep(delay)
        browser.close()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pattern = str(frames / "f%04d.png")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            str(a.fps),
            "-i",
            pattern,
            "-vf",
            "scale=1280:-2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "28",
            f"{out}.mp4",
        ],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            str(a.fps),
            "-i",
            pattern,
            "-vf",
            "scale=960:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer",
            f"{out}.gif",
        ],
        check=True,
    )
    shutil.copy(frames / f"f{n // 2:04d}.png", f"{out}_still.png")
    shutil.rmtree(frames)
    print(f"wrote {out}.gif, {out}.mp4, {out}_still.png")


if __name__ == "__main__":
    main()

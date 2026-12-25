from __future__ import annotations

import argparse
import asyncio
import base64
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import imageio_ffmpeg
import websockets

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "scripts" / "5_visuals" / "video" / "pikachu_film.html"
OUT = ROOT / "results" / "4_visuals" / "4_videos" / "1_pikachu_ddpm_then_ddim.mp4"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_offline_visuals import find_browser
from record_4d_video import CDP


def page_ws_url(port: int, timeout: float = 30) -> str:
    end = time.time() + timeout
    while time.time() < end:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=2) as r:
                for target in json.load(r):
                    if target.get("type") == "page" and PAGE.name in target.get("url", ""):
                        return target["webSocketDebuggerUrl"]
        except OSError:
            pass
        time.sleep(0.5)
    raise RuntimeError("Chrome did not open the page")


async def run(args) -> None:
    browser = find_browser()
    if browser is None:
        raise SystemExit("needs Google Chrome or Microsoft Edge")
    profile = tempfile.mkdtemp(prefix="pika_")
    chrome = subprocess.Popen([browser, "--headless=new", "--disable-gpu", "--use-angle=swiftshader",
                               "--enable-unsafe-swiftshader", "--hide-scrollbars", "--allow-file-access-from-files",
                               f"--remote-debugging-port={args.port}", "--remote-allow-origins=*",
                               f"--user-data-dir={profile}", f"--window-size={args.width},{args.height}", PAGE.as_uri()],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ffmpeg = None
    try:
        async with websockets.connect(page_ws_url(args.port), max_size=None) as ws:
            cdp = CDP(ws)
            await cdp.call("Emulation.setDeviceMetricsOverride", width=args.width, height=args.height,
                           deviceScaleFactor=1, mobile=False)
            await cdp.call("Page.reload")
            for _ in range(150):
                try:
                    if await cdp.eval("typeof window.__render === 'function'"):
                        break
                except RuntimeError:
                    pass
                await asyncio.sleep(0.2)
            else:
                raise RuntimeError("the renderer did not load (check scripts/5_visuals/video/pikachu_data.js)")
            duration = float(await cdp.eval("window.__duration"))

            if args.stills:
                args.out_dir.mkdir(parents=True, exist_ok=True)
                for t in args.stills:
                    await cdp.eval(f"window.__render({t})")
                    shot = await cdp.call("Page.captureScreenshot", format="png")
                    path = args.out_dir / f"t{t:06.2f}.png"
                    path.write_bytes(base64.b64decode(shot["data"]))
                    print("wrote", path)
                return

            times = [i / args.fps for i in range(int(round(duration * args.fps)) + 1)]
            times += [duration] * int(args.hold * args.fps)
            print(f"{len(times)} frames, {len(times) / args.fps:.1f} s of video at {args.fps} fps, {args.width}x{args.height}")
            args.out.parent.mkdir(parents=True, exist_ok=True)
            ffmpeg = subprocess.Popen(
                [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(args.fps),
                 "-c:v", "mjpeg", "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", str(args.crf),
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.out)],
                stdin=subprocess.PIPE)
            start = time.time()
            for i, t in enumerate(times):
                await cdp.eval(f"window.__render({t})")
                shot = await cdp.call("Page.captureScreenshot", format="jpeg", quality=args.quality)
                ffmpeg.stdin.write(base64.b64decode(shot["data"]))
                if i % 150 == 0 or i == len(times) - 1:
                    rate = (i + 1) / (time.time() - start)
                    print(f"frame {i + 1}/{len(times)}  {rate:.2f} fps  eta {(len(times) - i - 1) / rate / 60:.1f} min", flush=True)
            ffmpeg.stdin.close()
            if ffmpeg.wait() != 0:
                raise RuntimeError("ffmpeg failed")
            ffmpeg = None
            print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")
    finally:
        if ffmpeg is not None:
            ffmpeg.kill()
        chrome.terminate()
        try:
            chrome.wait(10)
        except subprocess.TimeoutExpired:
            chrome.kill()
        shutil.rmtree(profile, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description='Record the Pikachu car video (DDPM then DDIM, about 73 s) to results/4_visuals/4_videos.', formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--hold", type=float, default=1.0, help="seconds to rest on the last frame")
    ap.add_argument("--crf", type=int, default=20)
    ap.add_argument("--quality", type=int, default=92, help="JPEG quality of each captured frame")
    ap.add_argument("--port", type=int, default=9334)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--stills", type=float, nargs="*", help="only save PNG frames at these times (seconds)")
    ap.add_argument("--out-dir", type=Path, default=Path(tempfile.gettempdir()) / "pikachu_stills")
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()

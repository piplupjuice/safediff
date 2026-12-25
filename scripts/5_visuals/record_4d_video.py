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
VIS = ROOT / "results" / "4_visuals" / "3_interactive"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_offline_visuals import find_browser

DEFAULT_SEGMENTS = ["0:0:51", "1:36.5:51", "6:36.5:51"]


class CDP:
    def __init__(self, ws):
        self.ws, self.next_id = ws, 0

    async def call(self, method: str, **params):
        self.next_id += 1
        my_id = self.next_id
        await self.ws.send(json.dumps({"id": my_id, "method": method, "params": params}))
        while True:
            msg = json.loads(await self.ws.recv())
            if msg.get("id") == my_id:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})

    async def eval(self, expr: str):
        res = await self.call("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in res:
            raise RuntimeError(f"page error in {expr!r}: {res['exceptionDetails']}")
        return res["result"].get("value")


def page_ws_url(port: int, timeout: float = 30) -> str:
    end = time.time() + timeout
    while time.time() < end:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=2) as r:
                for target in json.load(r):
                    if target.get("type") == "page" and "SafeDiff_4D" in target.get("url", ""):
                        return target["webSocketDebuggerUrl"]
        except OSError:
            pass
        time.sleep(0.5)
    raise RuntimeError("Chrome did not open the page")


async def record(args) -> None:
    segments = [tuple(float(x) for x in s.split(":")) for s in args.segments]
    times = []
    for scene, t0, t1 in segments:
        n = int(round((t1 - t0) * args.fps))
        times += [(int(scene), t0 + i / args.fps) for i in range(n + 1)]
        times += [(int(scene), t1)] * int(args.hold * args.fps)
    print(f"{len(times)} frames, {len(times) / args.fps:.1f} s of video at {args.fps} fps, {args.width}x{args.height}")

    browser = find_browser()
    if browser is None:
        raise SystemExit("needs Google Chrome or Microsoft Edge")
    url = (VIS / "SafeDiff_4D.html").as_uri() + f"?record&scene={segments[0][0]:.0f}"
    profile = tempfile.mkdtemp(prefix="sd4d_")
    chrome = subprocess.Popen([browser, "--headless=new", "--disable-gpu", "--use-angle=swiftshader",
                               "--enable-unsafe-swiftshader", "--hide-scrollbars", f"--remote-debugging-port={args.port}",
                               "--remote-allow-origins=*", f"--user-data-dir={profile}",
                               f"--window-size={args.width},{args.height}", url],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ffmpeg = None
    try:
        async with websockets.connect(page_ws_url(args.port), max_size=None) as ws:
            cdp = CDP(ws)
            await cdp.call("Emulation.setDeviceMetricsOverride", width=args.width, height=args.height,
                           deviceScaleFactor=1, mobile=False)
            for _ in range(100):
                if await cdp.eval("typeof window.__render === 'function'"):
                    break
                await asyncio.sleep(0.2)
            else:
                raise RuntimeError("the page did not reach record mode")
            await cdp.eval("dispatchEvent(new Event('resize'))")

            args.out.parent.mkdir(parents=True, exist_ok=True)
            ffmpeg = subprocess.Popen(
                [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(args.fps),
                 "-c:v", "mjpeg", "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", str(args.crf),
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.out)],
                stdin=subprocess.PIPE)
            scene_now, start = int(segments[0][0]), time.time()
            for i, (scene, t) in enumerate(times):
                if scene != scene_now:
                    await cdp.eval(f"document.getElementById('sel').value = {scene}; loadScene({scene}); true")
                    scene_now = scene
                await cdp.eval(f"window.__render({t})")
                shot = await cdp.call("Page.captureScreenshot", format="jpeg", quality=args.quality)
                ffmpeg.stdin.write(base64.b64decode(shot["data"]))
                if i % 100 == 0 or i == len(times) - 1:
                    rate = (i + 1) / (time.time() - start)
                    print(f"frame {i + 1}/{len(times)}  {rate:.2f} fps  eta {(len(times) - i - 1) / rate / 60:.1f} min",
                          flush=True)
            ffmpeg.stdin.close()
            if ffmpeg.wait() != 0:
                raise RuntimeError("ffmpeg failed")
            ffmpeg = None
    finally:
        if ffmpeg is not None:
            ffmpeg.kill()
        chrome.terminate()
        try:
            chrome.wait(10)
        except subprocess.TimeoutExpired:
            chrome.kill()
        shutil.rmtree(profile, ignore_errors=True)
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser(description='Record SafeDiff_4D.html to results/4_visuals/4_videos/2_safediff_4d.mp4 frame by frame.', formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--segments", nargs="+", default=DEFAULT_SEGMENTS, help="scene:start:end, in page seconds")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--hold", type=float, default=1.5, help="seconds to rest on the last frame of each segment")
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--quality", type=int, default=92, help="JPEG quality of each captured frame")
    ap.add_argument("--port", type=int, default=9333)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "4_visuals" / "4_videos" / "2_safediff_4d.mp4")
    asyncio.run(record(ap.parse_args()))


if __name__ == "__main__":
    main()

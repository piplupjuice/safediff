from __future__ import annotations

import argparse
import shutil
import tempfile
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VIS = ROOT / "results" / "4_visuals" / "3_interactive"
IMAGES = ROOT / "results" / "4_visuals" / "2_images"
PLOTLY = "plotly-2.35.2.min.js"
EXPORTS = {
    "1_space_time_scene": ("hero", "Space-time view of a real test scene (height = time)"),
    "2_denoising_ddpm": ("denoise-ddpm", "DDPM: the same model needs 100 steps"),
    "3_denoising_ddim": ("denoise", "DDIM: 16 plans condense out of noise in 10 steps"),
    "4_tradeoff_3d": ("trade", "Safety, distance to the human path and jerk of every method"),
    "5_k_sweep": ("ksweep", "Near-miss rate vs number of candidates K (test, 3 seeds)"),
    "6_per_location": ("loc", "Near-miss rate per location: plain diffusion vs SafeDiff-CP"),
    "7_conformal": ("conf", "Conformal margin: promised vs delivered coverage"),
}

STILLS_4D = {
    "1_scene": "scene=0&t=4.5",
    "2_diffusion_noise": "scene=0&t=8.6",
    "3_diffusion_plans": "scene=0&t=14.9",
    "4_forecast_corridors": "scene=0&t=19.6",
    "5_score_and_pick": "scene=0&t=26.5",
    "6_drive_near_miss": "scene=0&t=33.2",
    "7_space_time_4d": "scene=0&t=49",
    "8_roundabout_space_time": "scene=1&t=50",
    "9_merging_space_time": "scene=6&t=50",
}

EXPORT_JS = """
const EXP = location.hash.startsWith('#export-') ? decodeURIComponent(location.hash.slice(8)) : null;
const EXP_TITLE = new URLSearchParams(location.search).get('title') || '';
function exportMode() {
  if (!EXP) return;
  const id = {hero:'hero3d', denoise:'denoise3d', 'denoise-ddpm':'denoise3d', trade:'trade3d', ksweep:'ksweep', loc:'loc', conf:'conf'}[EXP];
  const el = $(id), dark = EXP === 'hero';
  const box = document.createElement('div');
  box.style.cssText = `position:fixed;inset:0;background:${dark ? '#003a32' : '#ffffff'};z-index:9;padding:70px 30px 20px`;
  const h = document.createElement('div');
  h.textContent = EXP_TITLE;
  h.style.cssText = `position:absolute;top:22px;left:30px;font:700 30px 'Inter Tight',Inter,sans-serif;color:${dark ? '#ffffff' : '#10201c'}`;
  box.append(h, el); document.body.append(box);
  if (dark) { const key = document.querySelector('.key').cloneNode(true);
    key.style.cssText = 'position:absolute;left:30px;bottom:18px;font-size:17px;gap:24px;color:#e6f5c8';
    box.append(key); el.style.paddingBottom = '40px'; }
  el.style.cssText = 'width:100%;height:100%;margin:0';
  Plotly.Plots.resize(el);
}
"""


def build_page() -> Path:
    html = (VIS / "index.html").read_text(encoding="utf-8")
    data = (VIS / "viz_data.json").read_text(encoding="utf-8").replace("</", "<\\/")
    swaps = [
        ('<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>',
         f'<script id="vizdata" type="application/json">{data}</script>\n<script src="{PLOTLY}"></script>'),
        ("""  const res = await fetch('viz_data.json');
  const reader = res.body.getReader(); let got = 0; const parts = [];
  for (;;) { const {done, value} = await reader.read(); if (done) break; parts.push(value); got += value.length; status.textContent = `Loading the scenes… ${(got / 1e3).toFixed(0)} KB`; }
  const buf = new Uint8Array(got); let at = 0; for (const p of parts) { buf.set(p, at); at += p.length; }
  D = JSON.parse(new TextDecoder().decode(buf));""",
         """  D = JSON.parse(document.getElementById('vizdata').textContent);
  if (EXP) { document.documentElement.dataset.theme = 'light'; if (EXP === 'denoise-ddpm') sampler = 'ddpm'; }"""),
        ("""  drawAll(false);""", """  drawAll(false);
  exportMode();"""),
        ("""const cfg = {displaylogo:false, responsive:true, modeBarButtonsToRemove:['toImage','resetCameraLastSave3d','orbitRotation','tableRotation']};""",
         """const cfg = {displaylogo:false, responsive:true, modeBarButtonsToRemove:['resetCameraLastSave3d','orbitRotation','tableRotation'],
  toImageButtonOptions:{format:'png', scale:2, filename:'safediff_chart'}};""" + EXPORT_JS),
        ("""<p class="hint">These are the exact""",
         """<p class="hint">Save any chart as a PNG with the camera icon at its top right, after turning it to the angle you like.</p>
        <p class="hint">These are the exact"""),
    ]
    for old, new in swaps:
        if html.count(old) != 1:
            raise RuntimeError(f"index.html changed; cannot find: {old[:60]}")
        html = html.replace(old, new)
    out = VIS / "SafeDiff_3D.html"
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return out


def find_browser() -> str | None:
    for path in (r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                 r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                 r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"):
        if Path(path).is_file():
            return path
    return shutil.which("chrome") or shutil.which("msedge") or shutil.which("google-chrome")


def export_pngs(page: Path) -> None:
    browser = find_browser()
    if browser is None:
        print("no Chrome or Edge found: skipping the PNG export")
        return
    images = IMAGES
    images.mkdir(exist_ok=True)
    for name, (key, title) in EXPORTS.items():
        url = page.as_uri() + "?title=" + title.replace(" ", "%20") + f"#export-{key}"
        target = images / f"{name}.png"
        subprocess.run([browser, "--headless=new", "--disable-gpu", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                        "--hide-scrollbars", "--allow-file-access-from-files", "--window-size=1600,1100",
                        "--virtual-time-budget=15000", f"--screenshot={target}", url],
                       check=True, capture_output=True)
        print(f"wrote {target}")


def export_4d_stills() -> None:
    import numpy as np
    from PIL import Image
    browser = find_browser()
    if browser is None:
        print("no Chrome or Edge found: skipping the 4D stills")
        return
    page = (VIS / "SafeDiff_4D.html").as_uri()
    out = IMAGES / "4d"
    out.mkdir(parents=True, exist_ok=True)
    scale = 2
    with tempfile.TemporaryDirectory() as tmp:
        for name, query in STILLS_4D.items():
            raw = Path(tmp) / f"{name}.png"
            subprocess.run([browser, "--headless=new", "--disable-gpu", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                            "--hide-scrollbars", f"--force-device-scale-factor={scale}", "--window-size=1600,995",
                            "--virtual-time-budget=4000", f"--screenshot={raw}", f"{page}?{query}&export"],
                           check=True, capture_output=True)
            img = Image.open(raw).convert("RGB")
            r, g, b = (np.asarray(img, dtype=np.int16)[..., c] for c in range(3))
            page_px = ~((r > 240) & (g < 20) & (b > 240))
            rows, cols = np.flatnonzero(page_px.any(1)), np.flatnonzero(page_px.any(0))
            img.crop((0, 0, cols[-1] + 1, rows[-1] + 1)).save(out / f"{name}.png", optimize=True)
            print(f"wrote {out / name}.png")


if __name__ == "__main__":
    argparse.ArgumentParser(description="Build an offline copy of the 3D page and export each chart as a PNG.").parse_args()
    if not (VIS / "index.html").exists():
        raise SystemExit(f"{VIS} not found: the interactive pages are kept locally and are not part of the repository")
    export_pngs(build_page())
    export_4d_stills()

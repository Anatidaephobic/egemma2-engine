"""Temporary CI probe: which browser flags produce a screenshot on this runner."""
import os, subprocess, sys, tempfile
from pathlib import Path

from egemma2 import portable_helper

if sys.platform == "win32":
    from egemma2.windows_helper import find_browser
    cands = [find_browser(), Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")]
else:
    from egemma2.linux_helper import find_browser
    cands = [find_browser(), Path("/usr/bin/google-chrome")]
work = Path(tempfile.mkdtemp())
html = work / "p.html"
html.write_text("<body style='background:#c00'>hi</body>")
for browser in [c for c in cands if c and c.exists()]:
    base = portable_helper.browser_command(browser, html, work / "x.png", work / "prof", height=900)
    variants = {
        "as-is": base,
        "no-net-flags": [a for a in base if not a.startswith(("--host-resolver", "--proxy"))],
        "no-profile": [a for a in base if not a.startswith("--user-data-dir")],
        "no-disable-features": [a for a in base if not a.startswith(("--disable-features", "--blink-settings"))],
        "minimal": [str(browser), "--headless=new", "--screenshot=PNG", "--window-size=1280,900", html.as_uri()],
        "old-headless": [str(browser), "--headless", "--screenshot=PNG", "--window-size=1280,900", html.as_uri()],
    }
    for name, cmd in variants.items():
        out = work / f"{browser.stem}-{name}.png"
        cmd = [a.replace(str(work / "x.png"), str(out)).replace("PNG", str(out)) for a in cmd]
        cmd = [a.replace(str(work / "prof"), str(work / f"prof-{name}-{browser.stem}")) for a in cmd]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60, cwd=work)
        print(f"== {browser} {name}: rc={r.returncode} exists={out.exists()}")
        print("   stdout:", r.stdout.strip()[-300:])
        print("   stderr:", " | ".join(r.stderr.strip().splitlines()[-4:])[-600:])
print("files:", sorted(p.name for p in work.iterdir()))

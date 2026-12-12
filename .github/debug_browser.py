"""Temporary CI probe: why the HTML render test hangs or misrenders."""
import subprocess, sys, tempfile, time
from pathlib import Path

from PIL import Image

from egemma2 import portable_helper

if sys.platform == "win32":
    from egemma2.windows_helper import WindowsHelperClient as Client, find_browser
else:
    from egemma2.linux_helper import LinuxHelperClient as Client, find_browser
browser = find_browser()
extra = tuple(Client(ocr=lambda p, l: "")._browser_args())
work = Path(tempfile.mkdtemp())
body = ("<html><body style='margin:0;background:#fff'>"
        "<div style='height:1500px;background:#c00'>tall</div>{img}"
        "<script>document.body.style.background='#0f0'</script></body></html>")
pages = {
    "test-page": body.format(img="<img src='https://example.invalid/tracker.png'>"),
    "no-img": body.format(img=""),
}
for name, text in pages.items():
    src = work / f"{name}.html"
    src.write_text(text, encoding="utf-8")
    for mode in ("csp-copy", "raw"):
        page = portable_helper.script_free_copy(src, work / f"{name}-{mode}-copy.html") if mode == "csp-copy" else src
        for netflags in (True, False):
            png = work / f"{name}-{mode}-{netflags}.png"
            cmd = portable_helper.browser_command(browser, page, png, work / f"prof-{name}-{mode}-{netflags}",
                                                  height=1800, extra_args=extra)
            if not netflags:
                cmd = [a for a in cmd if not a.startswith(("--host-resolver", "--proxy"))]
            t = time.monotonic()
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
                rc = r.returncode; err = r.stderr
            except subprocess.TimeoutExpired as e:
                rc = "TIMEOUT"; err = (e.stderr or b"").decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
            time.sleep(2)
            px = None
            if png.exists():
                with Image.open(png) as im:
                    im = im.convert("RGB"); px = (im.size, im.getpixel((10, 10)), im.getpixel((10, 1600)))
            print(f"== {name} {mode} net={netflags}: rc={rc} {time.monotonic()-t:.1f}s png={px}")
            print("   stderr:", " | ".join(err.strip().splitlines()[-3:])[-400:])

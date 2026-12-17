"""Rebuild the PNG and ICO files from the three SVGs. Needs: pip install cairosvg pillow
Run: python make_icons.py launcher/assets/icon"""
import io, sys, cairosvg
from PIL import Image
d = sys.argv[1]
def r(path, s):
    return Image.open(io.BytesIO(cairosvg.svg2png(url=path, output_width=s, output_height=s))).convert("RGBA")
app = f"{d}/egemma2.svg"; tray = f"{d}/egemma2-tray.svg"; tmpl = f"{d}/egemma2-tray-template.svg"
for s in (16, 24, 32, 48, 64, 128, 256, 512, 1024):
    r(app, s).save(f"{d}/egemma2-{s}.png", optimize=True)
for s in (16, 20, 24, 32, 40, 48):
    r(tray, s).save(f"{d}/egemma2-tray-{s}.png", optimize=True)
for s, name in ((18, "egemma2-tray-template.png"), (36, "egemma2-tray-template@2x.png")):
    r(tmpl, s).save(f"{d}/{name}", optimize=True)
def ico(src, sizes, out):
    ims = [r(src, s) for s in sizes]
    ims[-1].save(out, format="ICO", sizes=[(s, s) for s in sizes], append_images=ims[:-1])
ico(app, [16, 24, 32, 48, 64, 128, 256], f"{d}/egemma2.ico")
ico(tray, [16, 20, 24, 32, 40, 48], f"{d}/egemma2-tray.ico")

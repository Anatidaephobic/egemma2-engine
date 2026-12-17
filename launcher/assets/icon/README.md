# egemma2 icon

The "Search e": a lowercase e whose tail turns into a magnifier handle, drawn as one stroke.

| File | Use |
| --- | --- |
| `egemma2.svg` | Source of the app icon (blue tile, white e) |
| `egemma2-16.png` … `egemma2-1024.png` | App icon at 16, 24, 32, 48, 64, 128, 256, 512 and 1024 px |
| `egemma2.ico` | Windows app icon for the .exe, shortcuts and installer (16 to 256 px) |
| `egemma2-tray.svg` | Source of the Windows tray icon (blue #4a86e8, shows on light and dark taskbars) |
| `egemma2-tray-16.png` … `egemma2-tray-48.png` | Windows tray icon at 16, 20, 24, 32, 40 and 48 px (100% to 300% scaling) |
| `egemma2-tray.ico` | The same tray sizes in one .ico |
| `egemma2-tray-template.svg` | Source of the macOS menu bar icon (black, used as a template image so macOS tints it) |
| `egemma2-tray-template.png`, `egemma2-tray-template@2x.png` | macOS menu bar icon at 18 and 36 px |

Change only the SVGs, then run `python make_icons.py launcher/assets/icon` (needs `pip install cairosvg pillow`) to rebuild the PNG and ICO files.

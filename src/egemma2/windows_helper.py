"""In-process Windows stand-in for the native macOS helper (Egemma2Helper.app).

It offers the same methods as :class:`egemma2.macos_helper.HelperClient`, so
Watch can use either one:

* PDFs: pypdfium2 (Apache-2.0/BSD, same PDFium engine as Chrome and Edge)
  for page counts, text, an artwork hint and rendering at <= 144 DPI.
* OCR: Windows' built-in ``Windows.Media.Ocr`` through the ``winrt`` packages
  when installed, otherwise RapidOCR if installed. With neither, OCR returns
  an empty string so files are indexed without OCR text instead of failing.
* HTML: a headless Microsoft Edge (or Chrome) with scripts disabled, a fresh
  profile and every network request sent to a dead proxy and an unresolvable
  host, mirroring the macOS helper's WebKit content rules.
* Telemetry: :mod:`egemma2.windows_platform`.

Nothing is imported or launched until the client is used.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Callable

from . import fs_guards
from .macos_helper import (
    DEFAULT_PDF_RENDER_EDGE,
    MAX_HTML_RENDER_BYTES,
    MAX_PDF_RENDER_EDGE,
    PdfPageInfo,
    SystemTelemetry,
    _absolute,
    _local_file,
    _positive_int,
)

_MAX_PIXELS_PER_POINT = 2.0  # 144 DPI at 72 points per inch, as on macOS.
_PDF_PAINTED_PATH_THRESHOLD = 8
_VIEWPORT = (1280, 900)
# Headless Edge needs more than WebKit's 3 s to start cold.
_BROWSER_TIMEOUT_FLOOR = 15.0

# pypdfium2 page object types (FPDF_PAGEOBJ_*).
_OBJ_PATH, _OBJ_IMAGE, _OBJ_SHADING, _OBJ_FORM = 2, 3, 4, 5


def _program_files() -> list[Path]:
    keys = ("ProgramFiles(x86)", "ProgramFiles", "ProgramW6432", "LOCALAPPDATA")
    return [Path(value) for key in keys if (value := os.environ.get(key))]


def find_browser() -> Path | None:
    """Locate Microsoft Edge (always present on Windows 10/11), else Chrome."""
    override = os.environ.get("EGEMMA2_HTML_BROWSER")
    if override:
        return Path(override) if Path(override).is_file() else None
    candidates = []
    for base in _program_files():
        candidates.append(base / "Microsoft" / "Edge" / "Application" / "msedge.exe")
        candidates.append(base / "Google" / "Chrome" / "Application" / "chrome.exe")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    for name in ("msedge", "chrome", "chromium", "google-chrome"):
        if found := shutil.which(name):
            return Path(found)
    return None


def browser_command(browser: Path, html: Path, png: Path, profile: Path, *, height: int) -> list[str]:
    """Headless screenshot command with scripts off and no network access."""
    width = _VIEWPORT[0]
    return [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        "--mute-audio",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-extensions",
        "--disable-sync",
        "--disable-background-networking",
        "--disable-component-update",
        "--disable-default-apps",
        "--disable-features=Translate,MediaRouter,OptimizationHints,AutofillServerCommunication",
        "--blink-settings=scriptEnabled=false",
        # Every hostname fails to resolve; IP literals go to a dead local proxy.
        "--host-resolver-rules=MAP * ~NOTFOUND",
        "--proxy-server=http://127.0.0.1:9",
        "--proxy-bypass-list=<-loopback>",
        f"--user-data-dir={profile}",
        f"--window-size={width},{height}",
        f"--screenshot={png}",
        html.as_uri(),
    ]


def _has_pdf_artwork(page: Any) -> bool:
    """Best-effort hint matching the macOS helper: images, shadings, forms or >= 8 paths."""
    paths = 0
    for obj in page.get_objects(max_depth=1):
        if obj.type in (_OBJ_IMAGE, _OBJ_SHADING, _OBJ_FORM):
            return True
        if obj.type == _OBJ_PATH:
            paths += 1
            if paths >= _PDF_PAINTED_PATH_THRESHOLD:
                return True
    return False


def _pixel_size(width: float, height: float, max_edge: int) -> tuple[float, int, int]:
    limit = float(min(max_edge, MAX_PDF_RENDER_EDGE))
    scale = min(_MAX_PIXELS_PER_POINT, limit / max(width, height))
    return scale, max(1, int(min(limit, -(-width * scale // 1)))), max(1, int(min(limit, -(-height * scale // 1))))


def _blank(image: Any) -> bool:
    extrema = image.convert("L").getextrema()
    return extrema[0] == extrema[1]


class WindowsOcr:
    """Pick the first OCR engine available; never raise when none is installed."""

    def __init__(self) -> None:
        self._engine: Callable[[Path, str], str] | None = None
        self.name = "none"
        self._probed = False

    def _probe(self) -> None:
        self._probed = True
        try:
            self._engine = self._winrt_engine()
            self.name = "windows.media.ocr"
            return
        except Exception:  # noqa: BLE001 - optional dependency or no OCR language installed
            pass
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]

            engine = RapidOCR()

            def rapid(path: Path, level: str) -> str:
                result, _ = engine(str(path))
                return "\n".join(line[1] for line in (result or []))

            self._engine, self.name = rapid, "rapidocr"
        except Exception:  # noqa: BLE001
            self._engine = None

    @staticmethod
    def _winrt_engine() -> Callable[[Path, str], str]:
        import asyncio

        from winrt.windows.graphics.imaging import BitmapDecoder  # type: ignore[import-not-found]
        from winrt.windows.media.ocr import OcrEngine  # type: ignore[import-not-found]
        from winrt.windows.storage import FileAccessMode, StorageFile  # type: ignore[import-not-found]

        engine = OcrEngine.try_create_from_user_profile_languages()
        if engine is None:
            raise RuntimeError("no Windows OCR language installed")

        async def recognize(path: Path) -> str:
            file = await StorageFile.get_file_from_path_async(str(path))
            stream = await file.open_async(FileAccessMode.READ)
            decoder = await BitmapDecoder.create_async(stream)
            bitmap = await decoder.get_software_bitmap_async()
            result = await engine.recognize_async(bitmap)
            return "\n".join(line.text for line in result.lines)

        return lambda path, level: asyncio.run(recognize(path))

    def __call__(self, path: Path, level: str = "fast") -> str:
        if not self._probed:
            self._probe()
        return self._engine(path, level) if self._engine is not None else ""


class WindowsHelperClient:
    """Drop-in for ``HelperClient`` on Windows; work runs in this process."""

    def __init__(self, *, ocr: Callable[[Path, str], str] | None = None,
                 telemetry_fn: Callable[[], SystemTelemetry] | None = None,
                 browser: Path | None = None) -> None:
        self._ocr = ocr if ocr is not None else WindowsOcr()
        self._telemetry_fn = telemetry_fn
        self._browser = browser
        self._entered = False
        self._pdfium: Any = None

    def __enter__(self) -> WindowsHelperClient:
        if self._entered:
            raise RuntimeError("Windows helper is already running")
        try:
            import pypdfium2 as pdfium
        except ImportError as exc:  # Watch treats a missing helper as optional.
            raise FileNotFoundError("pypdfium2 is not installed; PDF and HTML pages are skipped") from exc
        self._pdfium = pdfium
        self._entered = True
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._entered = False

    def _require(self) -> None:
        if not self._entered:
            raise RuntimeError("Windows helper is not running; use WindowsHelperClient as a context manager")

    def ping(self) -> bool:
        self._require()
        return True

    def telemetry(self) -> SystemTelemetry:
        self._require()
        if self._telemetry_fn is not None:
            return self._telemetry_fn()
        from .windows_platform import system_telemetry

        return system_telemetry()

    def preflight(self, paths: Iterable[fs_guards.PathLike]) -> dict[str, dict[str, Any]]:
        self._require()
        results: dict[str, dict[str, Any]] = {}
        for path in paths:
            key = os.fspath(path)
            try:
                with os.scandir(key) as entries:
                    next(entries, None)
                results[key] = {"readable": True, "errno": None}
            except OSError as exc:
                results[key] = {"readable": False, "errno": exc.errno}
        return results

    def ocr_image(self, path: fs_guards.PathLike, *, level: str = "fast") -> str:
        self._require()
        if not isinstance(level, str) or level not in {"fast", "accurate"}:
            raise ValueError("OCR level must be fast or accurate")
        path, _ = _local_file(path)
        return self._ocr(path, level)

    # --- PDF -----------------------------------------------------------------

    def _document(self, path: Path) -> Any:
        try:
            return self._pdfium.PdfDocument(str(path))
        except self._pdfium.PdfiumError as exc:
            raise RuntimeError(f"could not open PDF (or it is password protected): {exc}") from exc

    def _page(self, document: Any, page_number: int) -> Any:
        count = len(document)
        if not 1 <= page_number <= count:
            raise RuntimeError(f"page_number out of range (PDF has {count} pages)")
        return document[page_number - 1]

    def pdf_page_count(self, pdf_path: fs_guards.PathLike) -> int:
        self._require()
        path, _ = _local_file(pdf_path)
        document = self._document(path)
        try:
            return len(document)
        finally:
            document.close()

    def extract_pdf_page(self, pdf_path: fs_guards.PathLike, page_number: int) -> PdfPageInfo:
        self._require()
        page_number = _positive_int(page_number, "page_number")
        path, _ = _local_file(pdf_path)
        document = self._document(path)
        try:
            page = self._page(document, page_number)
            textpage = page.get_textpage()
            try:
                text = textpage.get_text_bounded()
            finally:
                textpage.close()
            artwork = _has_pdf_artwork(page)
            page.close()
            return PdfPageInfo(page_number=page_number, text=text.replace("\r\n", "\n"), has_visual_layout=artwork)
        finally:
            document.close()

    def render_pdf_page(
        self,
        pdf_path: fs_guards.PathLike,
        page_number: int,
        out_dir: fs_guards.PathLike,
        *,
        max_edge: int = DEFAULT_PDF_RENDER_EDGE,
    ) -> Path:
        """Render one 1-based page at up to 144 DPI and at most 2048 px per side."""
        self._require()
        page_number = _positive_int(page_number, "page_number")
        max_edge = _positive_int(max_edge, "max_edge")
        path, _ = _local_file(pdf_path)
        output = _absolute(out_dir)
        document = self._document(path)
        try:
            page = self._page(document, page_number)
            width, height = page.get_size()  # Points, rotation already applied.
            if not (width > 0 and height > 0):
                raise RuntimeError("invalid PDF page bounds")
            scale, pixels_wide, pixels_high = _pixel_size(width, height, max_edge)
            bitmap = page.render(scale=scale, fill_color=(255, 255, 255, 255), may_draw_forms=True)
            image = bitmap.to_pil().convert("RGB")
            if image.size[0] > pixels_wide or image.size[1] > pixels_high:
                image = image.crop((0, 0, min(image.size[0], pixels_wide), min(image.size[1], pixels_high)))
            output.mkdir(parents=True, exist_ok=True)
            destination = output / f"page-{page_number}-{uuid.uuid4()}.png"
            image.save(destination, format="PNG")
            page.close()
            return destination
        finally:
            document.close()

    # --- HTML ------------------------------------------------------------------

    def render_html(
        self,
        html_path: fs_guards.PathLike,
        out_dir: fs_guards.PathLike,
        *,
        max_viewports: int = 2,
        timeout_sec: float = 3.0,
    ) -> dict[str, Any]:
        """Snapshot up to two 1280x900 viewports of a local page with scripts and network off."""
        self._require()
        html_path, info = _local_file(html_path)
        if info.st_size > MAX_HTML_RENDER_BYTES:
            raise ValueError(f"HTML file size exceeds {MAX_HTML_RENDER_BYTES} bytes: {html_path}")
        if type(max_viewports) is not int or max_viewports < 1:
            raise ValueError("max_viewports must be a positive integer")
        if not (timeout_sec > 0 and timeout_sec < float("inf")):
            raise ValueError("timeout_sec must be positive and finite")
        browser = self._browser or find_browser()
        if browser is None:
            raise RuntimeError("Microsoft Edge or Chrome is required to render HTML")
        from PIL import Image

        count = min(max_viewports, 2)
        width, height = _VIEWPORT
        output = _absolute(out_dir)
        output.mkdir(parents=True, exist_ok=True)
        images: list[str] = []
        with tempfile.TemporaryDirectory(prefix="egemma2-edge-") as scratch:
            shot = Path(scratch) / "shot.png"
            command = browser_command(browser, html_path, shot, Path(scratch) / "profile", height=height * count)
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
            started = time.monotonic()
            try:
                subprocess.run(
                    command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    timeout=max(timeout_sec, _BROWSER_TIMEOUT_FLOOR), check=False, creationflags=flags,
                )
            except subprocess.TimeoutExpired:
                return {"images": images, "timed_out": True}
            if not shot.is_file():
                raise RuntimeError("browser produced no screenshot")
            with Image.open(shot) as full:
                full = full.convert("RGB")
                for index in range(count):
                    top = index * height
                    if top >= full.height:
                        break
                    view = full.crop((0, top, min(width, full.width), min(full.height, top + height)))
                    if index > 0 and _blank(view):
                        break  # The page ended within the first viewport.
                    destination = output / f"viewport-{uuid.uuid4()}.png"
                    view.save(destination, format="PNG")
                    images.append(str(destination))
            elapsed = time.monotonic() - started
        return {"images": images, "timed_out": False, "seconds": round(elapsed, 3)}


def default_helper_client() -> Any:
    """The platform's native helper client (not yet entered)."""
    if sys.platform == "win32":
        return WindowsHelperClient()
    from .macos_helper import HelperClient

    return HelperClient()

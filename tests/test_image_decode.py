"""Image decoding: HEIC support and a clear error for files that aren't readable images."""

from __future__ import annotations

import io

import pytest
from _heic_sample import HEIC_BYTES, HEIC_CENTER_RGB, HEIC_SIZE
from PIL import Image

from egemma2.engine_common import ImageDecodeError, load_image_input, register_heif


def test_heic_photos_decode(tmp_path):
    assert register_heif()
    path = tmp_path / "IMG_0001.HEIC"
    path.write_bytes(HEIC_BYTES)
    for source in (path, str(path), HEIC_BYTES):
        image = load_image_input(source)
        assert image.mode == "RGB" and image.size == HEIC_SIZE
        center = image.getpixel((HEIC_SIZE[0] // 2, HEIC_SIZE[1] // 2))
        assert all(abs(a - b) <= 8 for a, b in zip(center, HEIC_CENTER_RGB))


def test_unreadable_images_raise_image_decode_error(tmp_path):
    garbage = tmp_path / "broken.heic"
    garbage.write_bytes(b"not really a photo")
    with pytest.raises(ImageDecodeError, match="broken.heic"):
        load_image_input(garbage)
    truncated = tmp_path / "cut.png"
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (1, 2, 3)).save(buf, format="PNG")
    truncated.write_bytes(buf.getvalue()[:60])
    with pytest.raises(ImageDecodeError):
        load_image_input(truncated)
    with pytest.raises(ImageDecodeError):
        load_image_input(b"\x00\x01")
    # A missing file isn't a decoding problem.
    with pytest.raises(FileNotFoundError):
        load_image_input(tmp_path / "missing.jpg")

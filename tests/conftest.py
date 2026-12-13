"""Shared pytest setup."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest


def pytest_configure(config) -> None:
    # Windows puts the system temp folder under %LOCALAPPDATA%, which Watch never
    # indexes (like ~/Library on macOS), so tests that index tmp_path would find
    # nothing. It also can't live elsewhere under C:\Users: tests that pass their
    # own home would see the real profile as another user's home. Use a folder at
    # the root of the system drive instead, or EGEMMA2_TEST_TMP if set.
    if sys.platform != "win32" or config.option.basetemp:
        return
    base = os.environ.get("EGEMMA2_TEST_TMP")
    if base:
        root = Path(base)
    else:
        from egemma2._fsio import user_tag

        root = Path((os.environ.get("SystemDrive") or "C:") + "\\") / "egemma2-pytest" / user_tag()
    # pytest empties basetemp at the start of each run, so use a folder only it owns.
    # It creates only the last folder itself, so make the ones above it first.
    root.mkdir(parents=True, exist_ok=True)
    config.option.basetemp = str(root / "basetemp")



@pytest.fixture(autouse=True)
def _audio_tools_present(monkeypatch):
    """Watch tests fake the ffmpeg decoders, so they don't need ffmpeg installed (macOS and Windows CI
    don't have it). Tests of the missing-ffmpeg case patch this back."""
    from egemma2 import watch_v2

    monkeypatch.setattr(watch_v2, "missing_audio_tools", lambda: [])

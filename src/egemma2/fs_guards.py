"""Filesystem safety checks and resource policy for the background indexer."""

from __future__ import annotations

import json
import os
import re
import stat
import sys
import tempfile
from collections.abc import Collection, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from unicodedata import normalize
from uuid import uuid4

from . import _fsio, _iwork
from .chunking_v2 import should_skip_path

PathLike = str | os.PathLike[str]
SF_DATALESS = 0x40000000
# Windows cloud-file placeholders (OneDrive, iCloud for Windows, Dropbox Smart Sync).
# Opening or reading one downloads it, so treat them like macOS dataless files.
_WIN_PLACEHOLDER_ATTRIBUTES = (
    0x00001000  # FILE_ATTRIBUTE_OFFLINE
    | 0x00040000  # FILE_ATTRIBUTE_RECALL_ON_OPEN
    | 0x00400000  # FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS
)
_CACHE_HEADER = b"Signature: 8a477f597d28d172789f06886806bc55"
_TS_OFFSETS = ((0, 188, 376), (4, 196, 388))
_TS_EXTENSIONS = frozenset({".ts", ".mts", ".m2ts"})
_MEDIA_EXTENSIONS = {
    "image": frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif", ".heic"}),
    "audio": frozenset({".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".aiff"}),
    "video": frozenset({".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}) | _TS_EXTENSIONS,
}
_MEDIA_MODALITY = {
    ext: modality for modality, extensions in _MEDIA_EXTENSIONS.items() for ext in extensions
}
_MACHINE_STEM = re.compile(
    r"(?:[0-9]+|[0-9a-f]{8,}|[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"
    r"|(?:img|dsc|dscn|dji|pxl|vid|mvimg|mvi|gopr|gh|gpx)[_-]?[0-9]+(?:[_-][0-9]+)*)",
    re.IGNORECASE | re.ASCII,
)


def _stat_is_dataless(info: os.stat_result) -> bool:
    return bool(
        getattr(info, "st_flags", 0) & SF_DATALESS
        or getattr(info, "st_file_attributes", 0) & _WIN_PLACEHOLDER_ATTRIBUTES
    )


def is_dataless(path: PathLike) -> bool:
    """Check the entry itself for SF_DATALESS; propagate failed metadata lookups."""
    return _stat_is_dataless(os.lstat(path))


_default_is_dataless = is_dataless


def _entry_is_dataless(path: Path, info: os.stat_result) -> bool:
    # Reuse lstat in the ordinary case, while keeping the path-based policy hook
    # usable by injected probes (including synthetic placeholders in watch tests).
    return _stat_is_dataless(info) or (
        is_dataless is not _default_is_dataless and is_dataless(path)
    )


def _is_local_dir(path: PathLike) -> bool:
    info = os.lstat(path)
    return not _stat_is_dataless(info) and stat.S_ISDIR(info.st_mode)


def _read_local_prefix(path: PathLike, count: int) -> bytes:
    """Read a bounded prefix only from a regular, non-placeholder entry."""
    try:
        info = os.lstat(path)
        if _stat_is_dataless(info) or not stat.S_ISREG(info.st_mode):
            return b""
        with open(path, "rb", buffering=0) as file:
            return file.read(count)
    except OSError:
        return b""


def is_mpeg_ts(path: PathLike) -> bool:
    """Recognize three consecutive TS sync bytes in either supported layout."""
    return _is_ts_prefix(_read_local_prefix(path, _TS_OFFSETS[-1][-1] + 1))


def is_mpeg_ts_at(dir_fd: _fsio.DirRef, name: str, expected: os.stat_result) -> bool:
    """Sniff only the already-approved local file, relative to a verified directory."""
    fd = _fsio.open_at(dir_fd, name, os.O_RDONLY)
    try:
        actual = os.fstat(fd)
        if (not stat.S_ISREG(actual.st_mode) or _stat_is_dataless(actual)
                or (actual.st_dev, actual.st_ino, actual.st_mtime_ns, actual.st_ctime_ns, actual.st_size)
                != (expected.st_dev, expected.st_ino, expected.st_mtime_ns, expected.st_ctime_ns, expected.st_size)):
            raise OSError("File changed before transport-stream classification")
        return _is_ts_prefix(os.read(fd, _TS_OFFSETS[-1][-1] + 1))
    finally:
        os.close(fd)


def _is_ts_prefix(prefix: bytes) -> bool:
    return any(
        len(prefix) > offsets[-1] and all(prefix[offset] == 0x47 for offset in offsets)
        for offsets in _TS_OFFSETS
    )


def has_cachedir_tag(dir_path: PathLike) -> bool:
    """Return whether a local CACHEDIR.TAG starts with the exact spec signature."""
    directory = Path(dir_path)
    try:
        if not _is_local_dir(directory):
            return False
    except OSError:
        return False
    return _read_local_prefix(directory / "CACHEDIR.TAG", len(_CACHE_HEADER)) == _CACHE_HEADER


def is_noindex_dir(dir_path: PathLike) -> bool:
    """Recognize a local directory's .noindex suffix or marker without reading it."""
    directory = Path(dir_path)
    try:
        if not _is_local_dir(directory):
            return False
        return directory.name.endswith(".noindex") or stat.S_ISREG(
            os.lstat(directory / ".noindex").st_mode
        )
    except OSError:
        return False


_IGNORED_DIRS = frozenset({
    "venv", "node_modules", "__pycache__", "dist", "build", "target",
})  # Hidden directories are handled separately.
_PACKAGE_SUFFIXES = frozenset({
    ".app", ".bundle", ".framework", ".kext", ".pkg", ".xcodeproj", ".xcworkspace",
    ".photoslibrary", ".musiclibrary", ".tvlibrary", ".imovielibrary", ".fcpbundle",
    ".rtfd", ".pages", ".numbers", ".key", ".sparsebundle",
})
_BACKUP_NAMES = frozenset({
    "backups.backupdb", ".mobilebackups", ".timemachine", "com.apple.timemachine.localsnapshots",
})
# OS-installed trees and app/framework bundles. Skipped by default; Watch's
# include_system opt-in (`--include-system`) indexes them like other folders.
_SYSTEM_TREES = tuple(Path(path) for path in (
    "/system", "/library", "/applications", "/bin", "/sbin", "/usr", "/etc", "/private/etc",
))
_SYSTEM_PACKAGE_SUFFIXES = frozenset({".app", ".bundle", ".framework", ".kext", ".pkg"})
# Always skipped, even with include_system: device, network and firmlinked
# duplicate views, plus root-only system databases, swap and root's home.
_VIRTUAL_TREES = tuple(Path(path) for path in (
    "/dev", "/.vol", "/network", "/net", "/proc", "/sys", "/system/volumes",
))
_PRIVATE_SYSTEM_TREES = tuple(Path(path) for path in (
    "/private/var/db", "/private/var/vm", "/private/var/root", "/var/db", "/var/root",
))
SYSTEM_SKIP_REASONS = frozenset({"system_tree", "system_package"})
_CONTAINER_ROOTS = frozenset(map(Path, (
    "/", "/users", "/home", "/volumes", "/mnt", "/media", "/private", "/private/var", "/var",
)))
# Windows folders that exist on every NTFS volume and are never personal files.
_WINDOWS_PRIVATE_NAMES = frozenset({
    "$recycle.bin", "system volume information", "$winreagent", "config.msi", "$sysreset",
    "$windows.~bt", "$windows.~ws", "msocache",
})


def windows_system_trees(env: dict[str, str] | None = None) -> dict[str, tuple[str, ...]]:
    """Folded Windows paths for the OS install, private system data and container roots.

    Pure string work over ``ntpath`` so it can be tested on any platform.
    """
    import ntpath

    env = dict(os.environ if env is None else env)
    drive = (env.get("SystemDrive") or "C:").rstrip("\\/")

    def fold(*paths: str | None) -> tuple[str, ...]:
        out = []
        for path in paths:
            if path:
                out.append(normalize("NFC", ntpath.normpath(path).casefold()))
        return tuple(dict.fromkeys(out))

    return {
        "system": fold(
            env.get("SystemRoot") or env.get("windir") or drive + "\\Windows",
            env.get("ProgramFiles") or drive + "\\Program Files",
            env.get("ProgramFiles(x86)") or drive + "\\Program Files (x86)",
            env.get("ProgramW6432"),
            env.get("ProgramData") or drive + "\\ProgramData",
        ),
        "private": fold(drive + "\\Recovery", drive + "\\Windows.old", drive + "\\PerfLogs",
                        drive + "\\Users\\Default", drive + "\\Users\\Public\\AppData"),
        "containers": fold(drive + "\\", drive + "\\Users"),
    }


if sys.platform == "win32":  # pragma: no cover - exercised on Windows
    _WIN_TREES = windows_system_trees()
    _SYSTEM_TREES = _SYSTEM_TREES + tuple(map(Path, _WIN_TREES["system"]))
    _PRIVATE_SYSTEM_TREES = _PRIVATE_SYSTEM_TREES + tuple(map(Path, _WIN_TREES["private"]))
    _CONTAINER_ROOTS = _CONTAINER_ROOTS | frozenset(map(Path, _WIN_TREES["containers"]))


def _watch_path(path: PathLike) -> Path:
    path = Path(path).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    if path.anchor == "//":
        path = Path("/", *path.parts[1:])
    # Built-in macOS aliases, not arbitrary symlinks. /var is also where macOS
    # gives us temporary directories. For other paths keep entry identity intact.
    if sys.platform == "darwin" and path.parts[:2] in {("/", "var"), ("/", "tmp"), ("/", "etc")}:
        path = Path("/private", *path.parts[1:])
    return path


def _folded_path(path: Path) -> Path:
    # Denials should not depend on a volume's case or Unicode normalization behavior.
    return Path(normalize("NFC", os.fspath(path).casefold()))


def _configured_exclusions(paths: Iterable[PathLike]) -> frozenset[Path]:
    excluded: set[Path] = set()
    for name in paths:
        path = _watch_path(name)
        excluded.add(_folded_path(path))
        # A configured DB/state path may use an alias; deny the actual location as well.
        try:
            excluded.add(_folded_path(path.resolve()))
        except (OSError, RuntimeError):
            pass
    return frozenset(excluded)


class WatchEligibility:
    """Return a stable skip reason (or None) and available lstat metadata.

    Explicit roots are directories. They may select an ordinary mounted volume
    but do not override name rules, privacy markers, symlinks, system trees or
    other users' homes. Descendants must stay on the selected root's device.
    The bulk generated-media exception for explicit roots belongs to the walker,
    not this decision. Use ``root`` as the normalized path when walking.

    ``include_system`` lifts only the OS-tree (``system_tree``) and app/framework
    bundle (``system_package``) rules. Container roots, virtual and private
    system trees, ``~/Library``, other homes, backups, secrets, markers and
    document packages stay excluded.
    """

    def __init__(
        self, root: PathLike, scope: str = "personal", excluded_paths: Iterable[PathLike] = (),
        excluded_trees: Iterable[PathLike] = (), *, home: PathLike | None = None,
        include_system: bool = False,
    ) -> None:
        self.root = _watch_path(root)
        self.scope = scope
        self.include_system = include_system
        self._home = _watch_path(Path.home() if home is None else home)
        self._home_library = _folded_path(self._home / "Library")
        # Windows keeps per-user app data, caches and browser profiles here.
        self._home_appdata = _folded_path(self._home / "AppData")
        self._home_parents = {Path("/users"), Path("/home"), _folded_path(self._home.parent)} - {Path("/")}
        folded_root = _folded_path(self.root)
        self._root_is_container = folded_root in _CONTAINER_ROOTS or (
            # Any bare drive root, such as D:, is a container on Windows.
            bool(folded_root.drive) and folded_root == Path(folded_root.anchor)
        )
        self._excluded_paths = _configured_exclusions(excluded_paths)
        self._excluded_trees = _configured_exclusions(excluded_trees)

    def _is_excluded(self, folded: Path) -> bool:
        return folded in self._excluded_paths or any(folded.is_relative_to(p) for p in self._excluded_trees)

    def _name_reason(self, path: Path, *, allow_keynote_suffix: bool = False) -> str | None:
        folded = _folded_path(path)
        name = folded.name
        if self._is_excluded(folded):
            return "excluded"
        if _BACKUP_NAMES.intersection(folded.parts) or any(
            part.startswith("com.apple.timemachine.") for part in folded.parts
        ):
            return "backup"
        if any(folded.is_relative_to(p) for p in _VIRTUAL_TREES):
            return "virtual_tree"
        if any(folded.is_relative_to(p) for p in _PRIVATE_SYSTEM_TREES) or _WINDOWS_PRIVATE_NAMES.intersection(
            folded.parts
        ):
            return "private_system"
        if not self.include_system and any(folded.is_relative_to(p) for p in _SYSTEM_TREES):
            return "system_tree"
        if folded.is_relative_to(self._home_library) or (
            sys.platform == "win32" and folded.is_relative_to(self._home_appdata)
        ):
            return "home_library"
        if not path.is_relative_to(self._home) and any(p in folded.parents for p in self._home_parents):
            return "other_home"
        if name.endswith(".noindex"):
            return "noindex"
        if name == "cachedir.tag":
            return "marker"
        if should_skip_path(folded, scope=self.scope, allow_keynote_suffix=allow_keynote_suffix):
            return "path_rule"
        return None

    def _directory_reason(self, path: Path) -> str | None:
        suffix = path.suffix.lower()
        if suffix in _SYSTEM_PACKAGE_SUFFIXES:
            if not self.include_system:
                return "system_package"
        elif suffix in _PACKAGE_SUFFIXES:
            return "package"
        if path.name.startswith(".") or path.name.lower() in _IGNORED_DIRS:
            return "ignored_dir"
        if should_skip_path(path / "_", scope=self.scope):
            return "path_rule"
        return None

    def _marker_reason(self, directory: Path, info: os.stat_result) -> str | None:
        # Markers are checked only after the directory itself passes metadata rules.
        # Refuse to inspect a cache signature if it would cross a mount or cloud boundary.
        for name in (".noindex", "CACHEDIR.TAG"):
            marker = directory / name
            try:
                marker_info = marker.lstat()
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(marker_info.st_mode):
                continue
            if name == ".noindex":
                return "noindex"
            if self._is_excluded(_folded_path(marker)):
                return "excluded"
            if marker_info.st_dev != info.st_dev:
                return "mount"
            if _entry_is_dataless(marker, marker_info):
                return "dataless"
            fd = _fsio.open_dir(directory)
            try:
                opened_dir = _fsio.fstat_dir(fd)
                if (opened_dir.st_dev, opened_dir.st_ino) != (info.st_dev, info.st_ino):
                    return "unreadable"
                if _stat_is_dataless(opened_dir):
                    return "dataless"
                with open(marker, "rb", buffering=0,
                          opener=lambda _, flags: _fsio.open_at(fd, name, flags)) as file:
                    opened_info = os.fstat(file.fileno())
                    if (not stat.S_ISREG(opened_info.st_mode) or (opened_info.st_dev, opened_info.st_ino)
                            != (marker_info.st_dev, marker_info.st_ino)):
                        return "unreadable"
                    if _stat_is_dataless(opened_info):
                        return "dataless"
                    if file.read(len(_CACHE_HEADER)) == _CACHE_HEADER:
                        return "cachedir"
            finally:
                _fsio.close_dir(fd)
        return None

    def check(
        self, path: PathLike, *, stat_result: os.stat_result | None = None,
        markers: bool = True, parent_stat: os.stat_result | None = None,
        probe_iwork: bool = False,
    ) -> tuple[str | None, os.stat_result | None]:
        """Check paths before sniffing, extracting or constructing derived index work.

        Without ``parent_stat``, check ancestors first; use this form for linked
        assets and other arbitrary paths. A walker may pass an immediate parent's
        approved metadata to avoid rechecking it and its ancestors. ``stat_result``
        must be entry metadata from lstat (or DirEntry.stat without following links).
        The returned stat is for the requested entry, not a blocked ancestor.
        Set ``markers=False`` only for entries of an already approved directory or
        for metadata-only probes. ``probe_iwork`` allows a bounded format check on
        a local regular iWork candidate after the filesystem and privacy guards.
        Never pass paths with unresolved ``..`` segments.
        """
        path = _watch_path(path)
        if ".." in path.parts or not path.is_relative_to(self.root):
            return "outside_root", None
        if self._root_is_container:
            return "container_root", None
        if "\0" in os.fspath(path):
            return "invalid_path", None
        probe_iwork = probe_iwork and path != self.root and path.suffix.lower() in _iwork.EXTENSIONS
        if parent_stat is not None and path != self.root:
            return self._check_entry(
                path, stat_result, markers=markers, parent_stat=parent_stat, probe_iwork=probe_iwork,
            )
        if reason := self._name_reason(path, allow_keynote_suffix=probe_iwork):
            return reason, stat_result

        # Never resolve untrusted ancestors or stat a leaf through a denied directory.
        previous = None
        for current in (*reversed(path.parents), path):
            if current == Path(current.anchor):
                continue
            reason, info = self._check_entry(
                current, stat_result if current == path else None, markers=markers,
                parent_stat=previous if self.root in current.parents else None,
                require_directory=current != path or current == self.root,
                probe_iwork=probe_iwork and current == path,
            )
            if reason is not None:
                return reason, info if current == path else None
            previous = info
        return None, previous

    def _check_entry(
        self, path: Path, info: os.stat_result | None, *, markers: bool,
        parent_stat: os.stat_result | None, require_directory: bool = False, probe_iwork: bool = False,
    ) -> tuple[str | None, os.stat_result | None]:
        if reason := self._name_reason(path, allow_keynote_suffix=probe_iwork):
            return reason, info
        try:
            if info is None:
                info = _fsio.lstat(path)
            mode = info.st_mode
            if stat.S_ISLNK(mode):
                return "symlink", info
            if _entry_is_dataless(path, info):
                return "dataless", info
            if parent_stat is not None and parent_stat.st_dev != info.st_dev:
                return "mount", info
            directory = stat.S_ISDIR(mode)
            if not directory:
                if require_directory:
                    return "not_directory", info
                if not stat.S_ISREG(mode):
                    return "special", info
                if probe_iwork and not (
                    sys.platform == "darwin" and _iwork.is_iwork_archive(path, info=info, parent_info=parent_stat)
                ):
                    return ("path_rule" if path.suffix.lower() == ".key" else "unverified_iwork"), info
                return None, info
            if reason := self._directory_reason(path):
                return reason, info
            return (self._marker_reason(path, info) if markers else None), info
        except FileNotFoundError:
            return "missing", info
        except OSError:
            return "unreadable", info


def media_dataset_signal(name: str, *, transport_stream: bool = False) -> tuple[str, bool] | None:
    """Return (modality, machine-named) without filesystem access.

    Ambiguous .ts/.mts/.m2ts names only count if the caller has already recognized
    a transport stream, *after* checking eligibility. Count only eligible files.
    """
    stem, extension = os.path.splitext(name)
    extension = extension.lower()
    modality = _MEDIA_MODALITY.get(extension)
    if modality is None or (extension in _TS_EXTENSIONS and not transport_stream):
        return None
    return modality, _MACHINE_STEM.fullmatch(stem) is not None


class MediaDatasetTally:
    """Bounded counts for direct files of one directory, filled by the main walker."""

    def __init__(self) -> None:
        self._totals = dict.fromkeys(_MEDIA_EXTENSIONS, 0)
        self._generated = self._totals.copy()

    def add(self, name: str, *, transport_stream: bool = False) -> None:
        if signal := media_dataset_signal(name, transport_stream=transport_stream):
            modality, generated = signal
            self._totals[modality] += 1
            self._generated[modality] += generated

    def is_dataset(self, min_files: int = 300, min_ratio: float = 0.70) -> bool:
        return any(total and total >= min_files and self._generated[key] / total >= min_ratio
                   for key, total in self._totals.items())


def is_machine_generated_media_dataset(
    dir_path: PathLike, min_files: int = 300, min_ratio: float = 0.70,
) -> bool:
    """Check direct regular files for a large same-modality machine-named group.

    Numeric IDs, hex IDs, UUIDs and common camera filename patterns count as
    machine-generated. Callers should not apply this opt-out to explicit scan roots.
    """
    directory = Path(os.path.abspath(dir_path))
    if directory.parent == directory:
        return False
    tally = MediaDatasetTally()
    try:
        if not _is_local_dir(directory):
            return False
        with os.scandir(directory) as entries:
            for entry in entries:
                extension = os.path.splitext(entry.name)[1].lower()
                if extension not in _MEDIA_MODALITY:
                    continue
                transport_stream = extension in _TS_EXTENSIONS
                if transport_stream:
                    if not is_mpeg_ts(entry.path):
                        continue
                elif not entry.is_file(follow_symlinks=False):
                    continue
                tally.add(entry.name, transport_stream=transport_stream)
    except OSError:
        return False
    return tally.is_dataset(min_files, min_ratio)


def _canonical_entry_path(path: PathLike) -> str:
    """Resolve parent aliases (e.g. /tmp) but retain leaf symlink identity."""
    parent, leaf = os.path.split(os.path.abspath(path))
    return os.path.join(os.path.realpath(parent), leaf)


@dataclass(frozen=True)
class _Extraction:
    """Snapshot of a file version (mtime in nanoseconds) and the owning session."""

    path: str
    mtime: int
    size: int
    session_id: str

    @classmethod
    def from_record(cls, record: object) -> _Extraction:
        if not isinstance(record, dict) or record.keys() != {"path", "mtime", "size", "session_id"}:
            raise ValueError("invalid extraction record fields")
        path, mtime, size, session_id = (record[k] for k in ("path", "mtime", "size", "session_id"))
        if (not isinstance(path, str) or not os.path.isabs(path) or "\0" in path
                or type(mtime) is not int or type(size) is not int or size < 0
                or not isinstance(session_id, str)):
            raise ValueError("invalid extraction record values")
        # Normalize legacy entries written before parent aliases were canonicalized.
        return cls(_canonical_entry_path(path), mtime, size, session_id)

    @classmethod
    def snapshot(cls, path: str, session_id: str) -> _Extraction:
        info = os.lstat(path)
        return cls(path, info.st_mtime_ns, info.st_size, session_id)


class ExtractionQuarantine:
    """Persist slow extractions and quarantined versions under a local state directory.

    The caller marks extractions after 10 seconds, finishes successful work, and
    quarantines timed-out work after 45 seconds. Use a fresh session ID on restart
    and supply any other live IDs to recovery. State updates use a POSIX lock and
    per-journal atomic replacement; no input file is opened to obtain its version.
    """

    def __init__(self, state_dir: PathLike, session_id: str | None = None) -> None:
        """Use a stable journal directory and a caller-supplied or fresh session ID."""
        self.session_id = uuid4().hex if session_id is None else session_id
        self._state_dir = Path(os.path.abspath(state_dir))
        self._state_dir.mkdir(parents=True, exist_ok=True)
        self._extracting = self._state_dir / "extracting.json"
        self._quarantine = self._state_dir / "quarantine.json"

    @contextmanager
    def _locked(self) -> Iterator[None]:
        # flock on macOS/Linux, LockFileEx on Windows; the other helpers are portable.
        with (self._state_dir / ".extraction.lock").open("a+b") as lock:
            _fsio.lock_exclusive(lock, blocking=True)
            yield  # Closing the descriptor releases the lock, including on error.

    @staticmethod
    def _read(journal: Path) -> list[_Extraction]:
        try:
            with journal.open(encoding="utf-8") as file:
                records = json.load(file)
            if not isinstance(records, list):
                raise ValueError("expected a list of extraction records")
            return [_Extraction.from_record(record) for record in records]
        except FileNotFoundError:
            return []
        except (TypeError, ValueError, RecursionError):
            # ValueError includes JSONDecodeError and invalid UTF-8. We hold the
            # journal lock; link/unlink also protects existing backups from clobbering.
            base = journal.with_name(f"{journal.name}.corrupt")
            backup = base
            while True:
                try:
                    os.link(journal, backup, follow_symlinks=False)
                    break
                except FileExistsError:
                    backup = base.with_name(f"{base.name}.{uuid4().hex}")
            journal.unlink()
            return []

    @staticmethod
    def _write(journal: Path, records: list[_Extraction]) -> None:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=journal.parent, suffix=".tmp", delete=False,
        ) as file:
            temp_path = Path(file.name)
            try:
                json.dump([asdict(record) for record in records], file)
                file.flush()
                os.fsync(file.fileno())
                file.close()
                os.replace(temp_path, journal)
            finally:
                temp_path.unlink(missing_ok=True)

    def _journal_quarantine(self, records: list[_Extraction]) -> None:
        existing = self._read(self._quarantine)
        merged = list(dict.fromkeys([*existing, *records]))
        if merged != existing:
            self._write(self._quarantine, merged)

    def mark_started(self, path: PathLike) -> None:
        """Record the file's current version as in flight for this session."""
        key = _canonical_entry_path(path)
        with self._locked():
            records = self._read(self._extracting)
            retained = [r for r in records if (r.path, r.session_id) != (key, self.session_id)]
            retained.append(_Extraction.snapshot(key, self.session_id))
            if retained != records:
                self._write(self._extracting, retained)

    def mark_finished(self, path: PathLike) -> None:
        """Remove the in-flight entry for this path and session, if present."""
        key = _canonical_entry_path(path)
        with self._locked():
            records = self._read(self._extracting)
            retained = [r for r in records if (r.path, r.session_id) != (key, self.session_id)]
            if retained != records:
                self._write(self._extracting, retained)

    def recover_stale_sessions(self, active_session_ids: Collection[str] = ()) -> int:
        """Quarantine in-flight entries outside this session or the supplied live set."""
        live = {self.session_id, *active_session_ids}
        with self._locked():
            records = self._read(self._extracting)
            stale = [r for r in records if r.session_id not in live]
            if stale:
                # Write quarantine first: an interruption can leave duplicate state,
                # but must not lose a poison-file record. Recovery is idempotent.
                self._journal_quarantine(stale)
                self._write(self._extracting, [r for r in records if r.session_id in live])
            return len(stale)

    def quarantine_file(self, path: PathLike) -> None:
        """Quarantine the started version or, if unjournaled, the current version."""
        key = _canonical_entry_path(path)
        with self._locked():
            records = self._read(self._extracting)
            started = [r for r in records if (r.path, r.session_id) == (key, self.session_id)]
            self._journal_quarantine(started or [_Extraction.snapshot(key, self.session_id)])
            if started:
                self._write(self._extracting, [r for r in records if r not in started])

    def is_quarantined(self, path: PathLike, *, case_alias: os.stat_result | None = None) -> bool:
        """Check this version, optionally recognizing a synthesized case-insensitive name."""
        key = _canonical_entry_path(path)
        with self._locked():
            records = self._read(self._quarantine)
            if case_alias is not None:
                for record in records:
                    if record.path == key or record.path.casefold() != key.casefold():
                        continue
                    if (record.mtime, record.size) != (case_alias.st_mtime_ns, case_alias.st_size):
                        continue
                    try:
                        alias = Path(record.path).lstat()
                    except FileNotFoundError:
                        continue  # Distinct spelling on a case-sensitive filesystem.
                    except OSError:
                        return True  # An unverified alias of a quarantined version is unsafe.
                    if (alias.st_dev, alias.st_ino) == (case_alias.st_dev, case_alias.st_ino):
                        return True
            if not any(r.path == key for r in records):
                return False
            try:
                current = _Extraction.snapshot(key, self.session_id)
            except (FileNotFoundError, NotADirectoryError):
                current = None
            matches = [r for r in records if r.path == key and current is not None
                       and (r.mtime, r.size) == (current.mtime, current.size)]
            retained = [r for r in records if r.path != key] + matches
            if len(retained) != len(records):
                self._write(self._quarantine, retained)
            return bool(matches)


class ThermalState(StrEnum):
    """Thermal states emitted by the macOS helper (Windows always reports nominal)."""

    NOMINAL = "nominal"
    FAIR = "fair"
    SERIOUS = "serious"
    CRITICAL = "critical"


@dataclass(frozen=True)
class ThrottleDecision:
    """Hold heavy work; a CPU-only hold can be retried without bypassing safety."""

    hold: bool
    micro_sleep: bool
    cpu_only_hold: bool = False


def evaluate_throttle(
    low_power: bool,
    thermal_state: ThermalState | str,
    on_battery: bool,
    allow_on_battery: bool = False,
    non_self_cpu_load: float | None = None,
    num_cores: int = 8,
    hid_idle_seconds: float | None = None,
) -> ThrottleDecision:
    """Evaluate safety, recent non-self CPU usage (a fraction in [0, 1]), and HID idle."""
    thermal_state = ThermalState(str(thermal_state).strip().lstrip(".").lower())
    safety_hold = (
        low_power
        or thermal_state in (ThermalState.SERIOUS, ThermalState.CRITICAL)
        or (on_battery and not allow_on_battery)
    )
    cpu_limit = min(0.9, 0.5 + 0.05 * max(1, num_cores))
    cpu_only_hold = (
        not safety_hold and non_self_cpu_load is not None and cpu_limit <= non_self_cpu_load <= 1.0
    )
    return ThrottleDecision(
        hold=safety_hold or cpu_only_hold,
        micro_sleep=hid_idle_seconds is not None and hid_idle_seconds < 5.0,
        cpu_only_hold=cpu_only_hold,
    )


def compute_mlx_memory_caps(
    resident_weights_bytes: int, working_floor_bytes: int, headroom_bytes: int,
) -> tuple[int, int]:
    """Return (memory limit, cache limit) in bytes without touching MLX."""
    if resident_weights_bytes < 0:
        raise ValueError("resident_weights_bytes must be non-negative")
    memory_limit = max(resident_weights_bytes, resident_weights_bytes + working_floor_bytes + headroom_bytes)
    cache_limit = max(headroom_bytes // 2, 256 * 1024 * 1024)
    return memory_limit, cache_limit

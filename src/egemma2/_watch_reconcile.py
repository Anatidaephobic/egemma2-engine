"""Conservative, bounded Watch reconciliation. Not-seen is not deletion evidence."""

from __future__ import annotations

import os
import stat
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from . import _fsio
from .fs_guards import _stat_is_dataless
from .store_v2 import StoreV2, sqlite_int


def directory_stamp(st: os.stat_result) -> list[int]:
    """Bind a directory checkpoint to the volume, inode and entry-list version."""
    return [st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns]


def move_file(
    store: StoreV2, path: Path, st: os.stat_result, dir_id: int, scope: str, rel_path: str,
) -> int | None:
    """Move a same-scope occurrence without re-embedding or breaking its chunk IDs."""
    if st.st_ino <= 0 or store.get_file(path) is not None:
        return None
    rows = store._conn.execute(
        "SELECT id, path FROM files WHERE dev=? AND ino=? AND scope=? AND kind!='folder' LIMIT 2",
        (sqlite_int(st.st_dev), sqlite_int(st.st_ino), scope),
    ).fetchall()
    if len(rows) != 1:
        return None  # Ambiguous hard-link history (or a file not previously indexed).
    file_id, previous = rows[0]
    try:
        os.lstat(previous)
    except FileNotFoundError:
        pass
    except OSError:
        return None
    else:
        return None  # The original is still present; the discovery may be a hard link.
    with store._conn:
        store._conn.execute(
            "UPDATE files SET path=?, dir_id=? WHERE id=? AND path=?",
            (str(path), dir_id, file_id, previous),
        )
        store._conn.execute(
            "UPDATE fts SET rel_path=? WHERE rowid IN (SELECT id FROM chunks WHERE file_id=?)",
            (rel_path, file_id),
        )
    return int(file_id)


_Coverage = Callable[[Path], tuple[str, dict[str, Any]] | None]


def _confirmed_missing(path: Path, root: Path, coverage: _Coverage, indexed_device: int) -> bool:
    """Walk toward the old path. Only trust ENOENT under a still-covered parent."""
    current = root
    covered = coverage(current)
    if covered is None or covered[0] != "complete":
        return False
    try:
        st = current.lstat()
    except OSError:
        return False  # Missing roots and inaccessible volumes are never authoritative.
    device = st.st_dev
    if sqlite_int(device) != indexed_device or covered[1].get("stamp", [])[:2] != directory_stamp(st)[:2]:
        return False  # An unmounted volume may expose an ordinary directory at the mount point.
    for name in path.relative_to(root).parts:
        if (not stat.S_ISDIR(st.st_mode) or st.st_dev != device
                or _stat_is_dataless(st)):
            return False
        child = current / name
        try:
            st = child.lstat()
        except FileNotFoundError:
            try:
                return covered[1].get("stamp") == directory_stamp(_fsio.lstat(current))
            except OSError:
                return False
        except OSError:
            return False
        current = child
        covered = coverage(current)
        if covered is None or covered[0] != "complete":
            return False
    return False  # Still exists, even if newly excluded or unsupported.


def remember_file_vectors(store: StoreV2, file_id: int) -> None:
    """Remember only potentially orphaned keys, in SQLite rather than in RAM."""
    store._conn.execute(
        "INSERT OR IGNORE INTO watch_orphans SELECT chunk_key FROM chunks WHERE file_id=? AND chunk_key IS NOT NULL",
        (file_id,),
    )


def collect_vectors(store: StoreV2, *, limit: int = 128) -> tuple[int, bool]:
    keys = store._conn.execute("SELECT key FROM watch_orphans ORDER BY key LIMIT ?", (limit,)).fetchall()
    if not keys:
        return 0, True
    cur = store._conn.executemany(
        "DELETE FROM vectors WHERE chunk_key=? "
        "AND NOT EXISTS (SELECT 1 FROM chunks WHERE chunks.chunk_key=vectors.chunk_key) "
        "AND NOT EXISTS (SELECT 1 FROM directories WHERE directories.chunk_key=vectors.chunk_key)", keys,
    )
    store._conn.executemany("DELETE FROM watch_orphans WHERE key=?", keys)
    return int(cur.rowcount), len(keys) < limit


def review_files(
    store: StoreV2, root: Path, scope: str, after: str, coverage: _Coverage, *, limit: int = 64,
    stale_gist: Callable[[int, Path, int], bool] | None = None,
) -> tuple[str, int, int, bool]:
    """Review a keyset page after moves; return cursor, deletions, GC count, and EOF."""
    # Stored paths join with the native separator; the range is every path under it.
    prefix = str(root).rstrip(os.sep) + os.sep
    rows = store._conn.execute(
        "SELECT id, path, kind, dev, CASE WHEN kind='folder' THEN json_extract(info_json, '$.watch_dev') END "
        "FROM files WHERE path>=? AND path<? AND path>? AND scope=? "
        "ORDER BY path LIMIT ?",
        (prefix, prefix[:-1] + chr(ord(os.sep) + 1), after, scope, limit),
    ).fetchall()
    deleted = pruned = 0
    for fid, name, kind, dev, gist_device in rows:
        after = name
        actual = Path(name)
        if kind == "folder":  # Virtual .folder_gist has no corresponding directory entry.
            actual, dev = actual.parent, gist_device
        if not _confirmed_missing(actual, root, coverage, dev) and not (
            kind == "folder" and dev is not None and stale_gist and stale_gist(fid, actual, dev)
        ):
            continue
        with (nullcontext() if store._conn.in_transaction else store._conn):
            remember_file_vectors(store, fid)
            store._conn.execute("DELETE FROM fts WHERE rowid IN (SELECT id FROM chunks WHERE file_id=?)", (fid,))
            store._conn.execute("DELETE FROM files WHERE id=?", (fid,))
            pruned += collect_vectors(store)[0]
        deleted += 1
    return after, deleted, pruned, len(rows) < limit

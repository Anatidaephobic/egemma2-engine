"""Weight-free tests for conservative Watch reconciliation."""

import errno
from pathlib import Path

import numpy as np

from egemma2 import _fsio
from egemma2 import _watch_reconcile as reconcile
from egemma2.store_v2 import ChunkInput, StoreV2


def test_reconcile_covered_move_delete_and_shared_gc(tmp_path, monkeypatch):
    root = tmp_path / "root"
    other = tmp_path / "other"
    blocked = root / "blocked"
    folder = root / "gone-folder"
    for path in (blocked, folder, other):
        path.mkdir(parents=True)
    with StoreV2(tmp_path / "test.db") as store:
        for key in ("move", "gone", "shared", "dir", "blocked", "volume"):
            store.upsert_vector(key, np.ones(32, dtype=np.float32))

        def add(path, key):
            path.write_text("regional weather notes")
            st = path.stat()
            directory = store.upsert_directory(path.parent, path.parent.name, chunk_key="dir")
            fid = store.upsert_file(
                dir_id=directory, path=path, dev=st.st_dev, ino=st.st_ino, mtime=st.st_mtime,
                size=st.st_size, kind="doc",
            )
            [cid] = store.replace_file_chunks(fid, [ChunkInput(0, key, "text", body=key)])
            return fid, cid

        src = root / "before.md"
        move_id, chunk_id = add(src, "move")
        deleted = folder / "erase.md"
        add(deleted, "gone")
        shared = root / "share1.md"
        add(shared, "shared")
        add(root / "share2.md", "shared")
        denied = blocked / "hidden.md"
        add(denied, "blocked")
        unavailable = other / "offline.md"
        add(unavailable, "volume")
        other.rename(tmp_path / "unmounted")
        deleted.unlink()
        folder.rmdir()
        shared.unlink()
        dst = root / "after.md"
        src.rename(dst)
        denied.unlink()

        st = dst.lstat()
        did = store.upsert_directory(root, root.name, chunk_key="dir")
        assert reconcile.move_file(store, dst, st, did, "personal", str(dst.relative_to(root))) == move_id
        assert store.get_neighbor_chunks(dst, 0)[0].id == chunk_id
        assert store.search_fts("after")

        real_lstat = Path.lstat
        def safe_lstat(path):
            if path == denied:
                raise PermissionError(errno.EPERM, "not accessible")
            return real_lstat(path)
        monkeypatch.setattr(Path, "lstat", safe_lstat)
        stamp = reconcile.directory_stamp(_fsio.lstat(root))
        coverage = lambda path: ("complete", {"stamp": stamp}) if path == root else None
        assert reconcile.review_files(store, root, "personal", "", lambda _: None)[1:] == (0, 0, True)
        assert reconcile.review_files(store, root, "personal", "", coverage)[1:] == (2, 1, True)
        assert reconcile.review_files(store, root, "personal", "", coverage)[1:] == (0, 0, True)
        assert not store.has_vector("gone")
        assert all(store.has_vector(key) for key in ("shared", "dir", "move", "blocked", "volume"))
        assert store.get_file(denied) and store.get_file(unavailable)
        assert reconcile.review_files(store, other, "personal", "", lambda _: None)[1:] == (0, 0, True)


def test_review_does_not_prune_after_directory_changes_or_follow_alias(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    src = root / "a.md"
    src.touch()
    st = src.lstat()
    with StoreV2(tmp_path / "test.db") as store:
        did = store.upsert_directory(root, root.name)
        fid = store.upsert_file(dir_id=did, path=src, dev=st.st_dev, ino=st.st_ino, mtime=st.st_mtime,
                                size=0, kind="doc")
        stamp = reconcile.directory_stamp(_fsio.lstat(root))
        src.unlink()
        (root / "new.md").touch()
        assert reconcile.review_files(store, root, "personal", "", lambda _: ("complete", {"stamp": stamp}))[1:] == (0, 0, True)
        assert store.get_file(fid)


def test_unmounted_volume_revealing_mountpoint_never_deletes_indexed_files(tmp_path):
    root = tmp_path / "mount-point"
    root.mkdir()
    stamp = reconcile.directory_stamp(_fsio.lstat(root))
    with StoreV2(tmp_path / "test.db") as store:
        did = store.upsert_directory(root, root.name)
        fid = store.upsert_file(dir_id=did, path=root / "offline.md", dev=stamp[0] + 1, ino=1, mtime=1,
                                size=1, kind="doc")
        result = reconcile.review_files(store, root, "personal", "", lambda _: ("complete", {"stamp": stamp}))
        assert result[1:] == (0, 0, True)
        assert store.get_file(fid)

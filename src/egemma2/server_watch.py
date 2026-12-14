"""HTTP routes for Watch: saved settings, status, a widget summary, and Run Now / Dry Run.

A run started here is an ordinary `egemma2 watch --json` child process, the same
command the scheduler runs. It takes the same Watch lock, yields the GPU to this
server's interactive requests through the shared lock file, writes the same run
report, and can't take the server down if it fails. One run at a time.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from fastapi import APIRouter, Body, HTTPException
from pydantic import BaseModel

from . import watch_settings

_STDERR_TAIL_CHARS = 4000


class RunRequest(BaseModel):
    dry_run: bool = False


@dataclass
class WatchJob:
    """A Watch slice or dry run started by this server."""

    id: str
    dry_run: bool
    state: str  # "running", "finished", "failed" or "cancelled"
    started_at: str
    command: list[str]
    finished_at: Optional[str] = None
    exit_code: Optional[int] = None
    result: Optional[dict[str, Any]] = None
    error: Optional[str] = None
    stderr_tail: str = ""
    _process: Optional[subprocess.Popen] = field(default=None, repr=False)
    _cancel_requested: bool = field(default=False, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "dry_run": self.dry_run,
            "state": self.state,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "exit_code": self.exit_code,
            "result": self.result,
            "error": self.error,
            "stderr_tail": self.stderr_tail,
        }


def _popen_flags() -> int:
    # Keep a console window from flashing up when the server runs Watch on Windows.
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0


class WatchJobRunner:
    """Runs one `egemma2 watch` child process at a time and keeps the last one's outcome."""

    def __init__(
        self, env: Optional[dict[str, str]] = None, on_exit: Optional[Callable[[WatchJob, str], None]] = None,
    ) -> None:
        self._env = env
        self.on_exit = on_exit
        self._lock = threading.Lock()
        self._job: Optional[WatchJob] = None
        self._threads: list[threading.Thread] = []

    def current(self) -> Optional[WatchJob]:
        with self._lock:
            return self._job

    def is_running(self) -> bool:
        job = self.current()
        return job is not None and job.state == "running"

    def start(self, command: list[str], *, dry_run: bool) -> WatchJob:
        with self._lock:
            if self._job is not None and self._job.state == "running":
                raise RuntimeError("A Watch run started here is still going.")
            env = dict(os.environ if self._env is None else self._env)
            env["EGEMMA2_WATCH_TRIGGER"] = "server"
            env.setdefault("PYTHONUTF8", "1")
            job = WatchJob(
                id=uuid.uuid4().hex[:12], dry_run=dry_run, state="running",
                started_at=watch_settings._now_iso(), command=list(command),
            )
            job._process = subprocess.Popen(
                command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                env=env, creationflags=_popen_flags(),
            )
            self._job = job
            thread = threading.Thread(target=self._wait, args=(job,), name=f"egemma2-watch-{job.id}", daemon=True)
            self._threads.append(thread)
            thread.start()
            return job

    def _wait(self, job: WatchJob) -> None:
        assert job._process is not None
        out, err = job._process.communicate()
        stdout = out.decode("utf-8", errors="replace")
        stderr = err.decode("utf-8", errors="replace")
        result: Optional[dict[str, Any]] = None
        try:
            parsed = json.loads(stdout) if stdout.strip() else None
            result = parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            result = None
        with self._lock:
            job.exit_code = job._process.returncode
            job.result = result
            job.stderr_tail = stderr[-_STDERR_TAIL_CHARS:]
            if job._cancel_requested:
                final = "cancelled"
            elif job.exit_code == 0 and result is not None:
                final = "finished"
            else:
                final = "failed"
                lines = [line.strip() for line in stderr.splitlines() if line.strip()]
                job.error = lines[-1] if lines else f"Watch exited with code {job.exit_code}."
            job._process = None
        if self.on_exit is not None:
            # Runs before the job reads as done, so a client that sees it done also sees the tidy-up.
            try:
                self.on_exit(job, final)
            except Exception as exc:  # A status fix-up must never hide the job's own outcome.
                print(f"Couldn't tidy up after the Watch run: {exc}", file=sys.stderr)
        with self._lock:
            job.finished_at = watch_settings._now_iso()
            job.state = final

    def cancel(self) -> Optional[WatchJob]:
        with self._lock:
            job = self._job
            if job is None or job.state != "running" or job._process is None:
                return None
            job._cancel_requested = True
            # Watch slices are resumable: progress so far stays saved and the next run continues.
            job._process.terminate()
            return job

    def close(self, timeout: float = 10.0) -> None:
        self.cancel()
        deadline = time.monotonic() + timeout
        for thread in list(self._threads):
            thread.join(max(0.0, deadline - time.monotonic()))
        job = self.current()
        if job is not None and job._process is not None and job._process.poll() is None:
            job._process.kill()


def _index_info(db_path: Path) -> dict[str, Any]:
    if not db_path.is_file():
        return {"db_path": str(db_path), "exists": False}
    from .store_v2 import StoreV2

    with StoreV2(db_path) as store:
        stats = store.stats()
        files = int(store._conn.execute(f"SELECT COUNT(*) FROM files WHERE {watch_settings.REAL_FILES}").fetchone()[0])
    return {
        "db_path": str(db_path),
        "exists": True,
        "model_id": stats["model_id"],
        "dim": stats["dim"],
        "files": files,
        "chunks": stats["chunks"],
        "vectors": stats["vectors"],
    }


def _folder_counts(db_path: Path, folders: tuple[Path, ...]) -> list[dict[str, Any]]:
    from .store_v2 import _is_under_prefix, _normalize_prefix

    counts = {str(folder): 0 for folder in folders}
    prefixes = {str(folder): _normalize_prefix(folder) for folder in folders}
    if db_path.is_file():
        import sqlite3

        with sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=5.0) as conn:
            try:
                rows = conn.execute(f"SELECT path FROM files WHERE {watch_settings.REAL_FILES}").fetchall()
            except sqlite3.OperationalError:
                rows = []
        for (path,) in rows:
            for key, prefix in prefixes.items():
                if _is_under_prefix(path, prefix):
                    counts[key] += 1
    from .fs_guards import categories_reached

    return [
        {
            "path": str(folder),
            "exists": folder.is_dir(),
            "files_indexed": counts[str(folder)],
            # The System files / Apps categories this folder runs into, so the app can offer
            # those switches next to the folder instead of as if it indexed the whole disk.
            "reaches": sorted(categories_reached(folder)),
        }
        for folder in folders
    ]


def _left_out(job: Any, report: Optional[dict[str, Any]]) -> dict[str, int]:
    """What the newest run or preview skipped per System files / Apps category."""
    from .fs_guards import left_out_counts

    if job is not None and job.state == "finished" and isinstance(job.result, dict):
        return left_out_counts(job.result.get("discovery_skips"))
    return left_out_counts(((report or {}).get("stats") or {}).get("discovery_skips"))


def build_watch_router(
    *,
    db_path: Callable[[], Path],
    state_dir: Callable[[], Path],
    config_path: Callable[[], Path],
    runner: WatchJobRunner,
    command_prefix: Optional[list[str]] = None,
    before_run: Optional[Callable[[], None]] = None,
) -> APIRouter:
    """Watch routes. `command_prefix` replaces `python -m egemma2.cli` (tests use a stand-in)."""
    router = APIRouter()
    prefix = command_prefix or [sys.executable, "-m", "egemma2.cli"]

    def settle_report(job: WatchJob, final: str) -> None:
        # A run that was stopped or crashed can't write its own final report; close it here so
        # status doesn't show it running until it ages out.
        if job.dry_run or final == "finished":
            return
        report = watch_settings.read_report(db_path())
        if report and report.get("state") == "running" and report.get("trigger") == "server":
            watch_settings.close_report(
                db_path(), report, state=final, error=None if final == "cancelled" else job.error,
            )

    runner.on_exit = settle_report

    def load_config() -> tuple[watch_settings.SavedWatchConfig, bool]:
        try:
            return watch_settings.load_watch_config(config_path())
        except ValueError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    def config_payload(config: watch_settings.SavedWatchConfig, saved: bool) -> dict[str, Any]:
        return {
            "path": str(config_path()),
            "saved": saved,
            "config": config.to_dict(),
            "rules": watch_settings.rule_entries(config.folders, config.allow, config.deny),
        }

    def running_now(report: Optional[dict[str, Any]]) -> bool:
        return runner.is_running() or bool(report and report.get("state") == "running")

    def build_command(dry_run: bool) -> list[str]:
        db = db_path()
        command = [*prefix, "watch", "--json", "--db", str(db), "--state-dir", str(state_dir())]
        if config_path().is_file():
            command += ["--config", str(config_path())]
        if db.is_file():
            # Match the index's identity, so a run never trips the model/dim compatibility check.
            info = _index_info(db)
            if info.get("model_id"):
                command += ["--model", str(info["model_id"])]
            if info.get("dim"):
                command += ["--dim", str(info["dim"])]
        if dry_run:
            command.append("--dry-run")
        return command

    @router.get("/v1/watch/config")
    def get_config() -> dict[str, Any]:
        return config_payload(*load_config())

    @router.put("/v1/watch/config")
    def put_config(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            config = watch_settings.SavedWatchConfig.from_dict(body)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        watch_settings.save_watch_config(config, config_path())
        return config_payload(config, True)

    @router.delete("/v1/watch/config")
    def reset_config() -> dict[str, Any]:
        path = config_path()
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        return config_payload(watch_settings.SavedWatchConfig.default(), False)

    @router.get("/v1/watch/status")
    def status() -> dict[str, Any]:
        config, saved = load_config()
        db = db_path()
        report = watch_settings.read_report(db)
        job = runner.current()
        return {
            "running": running_now(report),
            "config_path": str(config_path()),
            "config_saved": saved,
            "config": config.to_dict(),
            "rules": watch_settings.rule_entries(config.folders, config.allow, config.deny),
            "index": _index_info(db),
            "folders": _folder_counts(db, config.folders),
            "left_out": _left_out(job, report),
            "last_run": report,
            "job": job.to_dict() if job else None,
            "problems": watch_settings.report_problems(report)
            + ([f"The last run started here failed: {job.error}"] if job and job.state == "failed" else []),
        }

    @router.get("/v1/watch/summary")
    def summary() -> dict[str, Any]:
        db = db_path()
        report = watch_settings.read_report(db)
        stats = (report or {}).get("stats") or {}
        job = runner.current()
        problems = watch_settings.report_problems(report)
        if job and job.state == "failed" and not job.dry_run:
            problems.append(f"The last run started here failed: {job.error}")
        last_run = None
        if report:
            last_run = {
                "state": report.get("state"),
                "trigger": report.get("trigger"),
                "started_at": report.get("started_at"),
                "finished_at": report.get("finished_at"),
                "duration_seconds": report.get("duration_seconds"),
                "files_scanned": stats.get("files_scanned"),
                "chunks_embedded": stats.get("chunks_embedded_pass1"),
                "chunks_backfilled": stats.get("chunks_backfilled_pass2"),
                "files_deleted": stats.get("files_deleted"),
                "files_quarantined": stats.get("files_quarantined"),
                "quarantined_files": stats.get("quarantined_files") or [],
                "audio_waiting_files": stats.get("audio_waiting_files") or 0,
                "missing_audio_tools": stats.get("missing_audio_tools") or [],
                "timed_out": stats.get("timed_out_slice"),
                "held": stats.get("held"),
                "hold_reason": stats.get("hold_reason"),
            }
        return {
            "state": "running" if running_now(report) else ("idle" if report else "never_run"),
            "files_indexed": watch_settings._files_indexed(db),
            "last_run": last_run,
            "problems": problems,
        }

    @router.post("/v1/watch/run", status_code=202)
    def start_run(req: RunRequest = Body(default_factory=RunRequest)) -> dict[str, Any]:
        if runner.is_running():
            raise HTTPException(status_code=409, detail="A Watch run started here is still going.")
        if not req.dry_run:
            report = watch_settings.read_report(db_path())
            if report and report.get("state") == "running":
                raise HTTPException(status_code=409, detail="Watch is already running (started outside the server).")
            if before_run is not None:
                before_run()
        try:
            job = runner.start(build_command(req.dry_run), dry_run=req.dry_run)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"job": job.to_dict()}

    @router.get("/v1/watch/run")
    def get_run() -> dict[str, Any]:
        job = runner.current()
        return {"job": job.to_dict() if job else None}

    @router.post("/v1/watch/run/cancel")
    def cancel_run() -> dict[str, Any]:
        job = runner.cancel()
        if job is None:
            raise HTTPException(status_code=404, detail="No Watch run started here is going.")
        return {"job": job.to_dict()}

    return router

"""Sequential render queue. Each job runs `python -m justkey_gui.worker` in its own
process (never inference in the GUI process); events arrive as JSON lines."""
from __future__ import annotations

import copy
import itertools
import json
import os
import signal
import sys
import tempfile
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from PySide6.QtCore import QEventLoop, QObject, QProcess, QProcessEnvironment, QTimer, Signal

from justkey_gui import exclusion, options
from justkey_gui.worker import clip_name

LOG_CAP = 2000
# Feature caches run_inference leaves behind if its finally never ran (SIGKILL, crash).
TEMP_SUFFIXES = ("_rvm_feat.f16", "_baton.f16", "_foundation_cradio.f32", "_foundation_moge.f32")


class JobState(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class Job:
    id: int
    name: str
    values: dict
    argv: list[str]
    state: JobState = JobState.QUEUED
    fraction: float = 0.0
    done_frames: int = 0
    total_frames: int | None = None
    eta_s: float | None = None
    stage: str = ""
    message: str = ""
    error: str | None = None
    error_kind: str | None = None
    error_detail: str | None = None
    log: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    started_at: float | None = None
    finished_at: float | None = None
    pid: int | None = None  # worker pid == its process group id


class JobQueue(QObject):
    job_added = Signal(object)
    job_updated = Signal(object)
    job_finished = Signal(object)
    idle = Signal()

    def __init__(self, parent=None, python: str = sys.executable, autostart: bool = True,
                 kill_grace_s: float = 5.0):
        super().__init__(parent)
        self.python, self.autostart, self.kill_grace_s = python, autostart, kill_grace_s
        self._jobs: list[Job] = []
        self._ids = itertools.count(1)
        self._tmp = tempfile.TemporaryDirectory(prefix="justkey_jobs_")
        self._proc: QProcess | None = None
        self._cur: Job | None = None

    # --- public API -----------------------------------------------------
    def add(self, values: dict, name: str | None = None) -> Job:
        errors = options.validate(values)
        mask = values.get("exclusion")
        if mask and exclusion.crop_box(exclusion.rasterize(mask)) is None:
            errors.append(exclusion.ALL_PAINTED)
        if errors:
            raise ValueError("\n".join(errors))
        job = Job(next(self._ids), name or Path(values["input"]).name,
                  copy.deepcopy(values), options.build_argv(values))
        self._jobs.append(job)
        self.job_added.emit(job)
        if self.autostart:
            self.start()
        return job

    def jobs(self) -> list[Job]:
        return list(self._jobs)

    def get(self, job_id) -> Job | None:
        return next((j for j in self._jobs if j.id == job_id), None)

    def running(self) -> Job | None:
        return self._cur

    def set_autostart(self, on: bool):
        self.autostart = bool(on)
        if on:
            self.start()

    def start(self):
        if self._proc is not None:
            return
        job = next((j for j in self._jobs if j.state == JobState.QUEUED), None)
        if job is None:
            return
        path = Path(self._tmp.name) / f"job_{job.id}.json"
        path.write_text(json.dumps({"argv": job.argv, "prores_quality": job.values.get("prores_quality"),
                                    "exclusion": job.values.get("exclusion")}))
        proc = QProcess(self)
        proc.setProgram(self.python)
        proc.setArguments(["-m", "justkey_gui.worker", str(path)])
        proc.setWorkingDirectory(str(options.REPO_ROOT))
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        # Fragmentation makes Auto's larger Low-VRAM windows run out of memory. PyTorch 2.9 ignores the newer
        # name PYTORCH_ALLOC_CONF for this setting.
        if not env.contains("PYTORCH_CUDA_ALLOC_CONF"):
            env.insert("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        proc.setProcessEnvironment(env)
        self._proc, self._cur, self._path = proc, job, path
        self._buf = {"out": b"", "err": b""}
        self._end = None          # "done" / "error" once the worker reported it
        self._cancelling = False
        self._kill_timer = None
        job.state, job.started_at, job.stage, job.message = JobState.RUNNING, time.time(), "starting", "Starting"
        proc.readyReadStandardOutput.connect(lambda: self._read(proc, "out"))
        proc.readyReadStandardError.connect(lambda: self._read(proc, "err"))
        proc.finished.connect(lambda code, status: self._finished(proc, code, status))
        proc.errorOccurred.connect(lambda err: self._proc_error(proc, err))
        self.job_updated.emit(job)
        proc.start()

    def cancel(self, job_id):
        job = self.get(job_id)
        if job is None:
            return
        if job.state == JobState.QUEUED:
            job.state, job.finished_at, job.message = JobState.CANCELLED, time.time(), "Cancelled"
            self.job_updated.emit(job)
            self.job_finished.emit(job)
        elif job is self._cur and not self._cancelling:
            self._cancelling = True
            job.message = "Cancelling..."
            # SIGTERM only the worker: it unwinds through run_inference's finally (ffmpeg
            # writers closed, temp files removed). The whole group gets SIGKILL afterwards.
            pid = self._proc.processId()
            if pid:
                try:
                    os.kill(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            proc = self._proc
            self._kill_timer = QTimer(self)
            self._kill_timer.setSingleShot(True)
            self._kill_timer.timeout.connect(lambda: proc is self._proc and self._force_kill())
            self._kill_timer.start(int(self.kill_grace_s * 1000))
            self.job_updated.emit(job)

    def remove(self, job_id) -> bool:
        job = self.get(job_id)
        if job is None or job is self._cur:
            return False
        self._jobs.remove(job)
        return True

    def retry(self, job_id) -> Job | None:
        job = self.get(job_id)
        if job is None or job.state not in (JobState.FAILED, JobState.CANCELLED):
            return None
        return self.add(job.values, job.name)

    def shutdown(self):
        """Cancel the running job and wait for its process to end (call on app exit)."""
        self.autostart = False
        proc = self._proc
        if proc is None:
            return
        self.cancel(self._cur.id)
        if not proc.waitForFinished(int((self.kill_grace_s + 5) * 1000)):
            self._force_kill()
            proc.waitForFinished(5000)

    def wait_idle(self, timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        loop = QEventLoop()
        timer = QTimer()
        timer.timeout.connect(lambda: (self._busy() and time.monotonic() < deadline) or loop.quit())
        timer.start(20)
        if self._busy():
            loop.exec()
        timer.stop()
        return not self._busy()

    # --- internals ------------------------------------------------------
    def _busy(self) -> bool:
        return any(j.state in (JobState.QUEUED, JobState.RUNNING) for j in self._jobs)

    def _signal_group(self, sig):
        pid = self._cur.pid if self._cur else None
        if pid:
            try:
                os.killpg(pid, sig)
            except (ProcessLookupError, PermissionError):
                pass

    def _force_kill(self):
        self._signal_group(signal.SIGKILL)
        if self._proc is not None:
            self._proc.kill()  # in case the worker died before its setsid()

    def _read(self, proc, ch):
        if proc is not self._proc:
            return
        data = bytes(proc.readAllStandardOutput() if ch == "out" else proc.readAllStandardError())
        *lines, self._buf[ch] = (self._buf[ch] + data).split(b"\n")
        for raw in lines:
            self._line(ch, raw.decode("utf-8", "replace").rstrip("\r"))
        if lines:
            self.job_updated.emit(self._cur)

    def _log(self, job, text):
        job.log.append(text)
        if len(job.log) > LOG_CAP + 200:
            del job.log[:-LOG_CAP]

    def _line(self, ch, text):
        job = self._cur
        ev = None
        if ch == "out":
            try:
                ev = json.loads(text)
                kind = ev["event"]
            except (ValueError, TypeError, KeyError):
                ev = None
        if ev is None:
            self._log(job, text)
        elif kind == "log":
            self._log(job, str(ev.get("line", "")))
        elif kind == "started":
            job.pid = ev.get("pid")
        elif kind == "stage":
            job.stage, job.message = ev.get("stage", ""), ev.get("message", "")
        elif kind == "progress":
            job.done_frames = ev.get("done") or 0
            job.total_frames = ev.get("total")
            job.fraction = float(ev.get("fraction") or 0.0)
            job.eta_s = ev.get("eta_s")
        elif kind == "warning":
            job.warnings.append(ev.get("message", ""))
        elif kind == "done":
            job.outputs = list(ev.get("outputs") or [])
            self._end = "done"
        elif kind == "error":
            job.error, job.error_kind = ev.get("message"), ev.get("kind")
            job.error_detail = ev.get("detail")
            self._end = "error"

    def _proc_error(self, proc, err):
        if proc is self._proc and err == QProcess.ProcessError.FailedToStart:
            job = self._cur
            job.error, job.error_kind = f"Could not start the render process ({proc.errorString()}).", "crash"
            self._finish(proc, JobState.FAILED)

    def _finished(self, proc, code, status):
        if proc is not self._proc:
            return
        self._read(proc, "out")
        self._read(proc, "err")
        for ch, rest in self._buf.items():
            if rest:
                self._line(ch, rest.decode("utf-8", "replace"))
        job = self._cur
        if self._end == "done":
            state = JobState.DONE
            job.fraction = 1.0
        elif self._cancelling or job.error_kind == "cancelled":
            state = JobState.CANCELLED
            job.error, job.error_kind = "The render was cancelled.", "cancelled"
        elif self._end == "error":
            state = JobState.FAILED
        else:
            how = (f"exit code {code}" if status == QProcess.ExitStatus.NormalExit
                   else f"killed by signal {code}")
            job.error, job.error_kind = f"The render process crashed ({how}).", "crash"
            job.error_detail = "\n".join(job.log[-50:])
            state = JobState.FAILED
        self._finish(proc, state)

    def _finish(self, proc, state):
        job = self._cur
        self._signal_group(signal.SIGKILL)  # sweep ffmpeg children the worker left behind
        if self._kill_timer is not None:
            self._kill_timer.stop()
        if state != JobState.DONE and job.stage not in ("", "starting", "loading"):
            self._remove_temp(job)
        self._path.unlink(missing_ok=True)
        proc.deleteLater()
        self._proc = self._cur = None
        job.state, job.finished_at, job.eta_s = state, time.time(), None
        job.message = {JobState.DONE: "Done", JobState.CANCELLED: "Cancelled"}.get(state, job.error or "Failed")
        self.job_updated.emit(job)
        self.job_finished.emit(job)
        if self.autostart:
            self.start()
        if self._proc is None:
            self.idle.emit()

    @staticmethod
    def _remove_temp(job):
        tmp = Path(job.values.get("temp_dir") or options.BY_DEST["temp_dir"].default)
        clip = clip_name(job.values.get("input", ""))
        for suffix in TEMP_SUFFIXES:
            try:
                (tmp / f"{clip}{suffix}").unlink(missing_ok=True)
            except OSError:
                pass

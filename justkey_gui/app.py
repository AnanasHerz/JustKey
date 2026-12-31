"""JustKey main window: wires settings, viewer, job queue and GPU checks together."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import QProcess, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QCursor, QDesktopServices, QIcon, QKeySequence
from PySide6.QtWidgets import (QApplication, QDialog, QDialogButtonBox, QDockWidget, QFileDialog,
                               QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPlainTextEdit, QPushButton,
                               QSizePolicy, QToolBar, QToolButton, QVBoxLayout, QWidget)

from . import gpu, options, theme
from .jobs import JobQueue, JobState
from .jobs_panel import JobsPanel
from .settings_panel import SettingsPanel
from .viewer import IMAGE_EXTS, Viewer
from .worker import clip_name  # mirrors infer.py's output naming

ICON = Path(__file__).with_name("assets") / "justkey.png"


def _xdg(var: str, fallback: str) -> Path:
    return Path(os.environ.get(var) or Path.home() / fallback) / "justkey"


def extract_frame(src: str, frame: int, dest_dir: Path, name: str) -> Path:
    """Copy frame `frame` (0-based, the viewer's numbering) of a clip into a one-frame clip that infer.py
    reads exactly like the original: a lossless FFV1 .mov for videos, a one-image folder for frame folders."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    srcp = Path(src)
    if srcp.is_dir():
        frames = sorted(f for f in srcp.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        if frame >= len(frames):
            raise RuntimeError(f"{srcp.name} has only {len(frames)} frames.")
        out = dest_dir / name
        out.mkdir()
        shutil.copy2(frames[frame], out / frames[frame].name)
        return out
    info = gpu.probe_clip(src)
    if info is None or not info.fps:
        raise RuntimeError(f"Couldn't read {srcp.name} with ffprobe.")
    out = dest_dir / f"{name}.mov"  # FFV1 in .mov: lossless with an exact frame count (.mkv/.avi report 2)
    t = max(0.0, (frame - 0.5) / info.fps)  # half a frame early, so frame `frame` is the first one kept
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-ss", f"{t:.6f}", "-i", src,
                        "-map", "0:v:0", "-frames:v", "1", "-c:v", "ffv1", str(out)],
                       capture_output=True, text=True, timeout=120)
    if r.returncode or not out.exists():
        raise RuntimeError(f"ffmpeg couldn't extract frame {frame + 1} of {srcp.name}:\n{r.stderr.strip()}")
    return out


class LogDialog(QDialog):
    """Runs a helper script (not inference) in its own process and shows its output."""

    def __init__(self, title: str, args: list[str], parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(760, 420)
        self.text = QPlainTextEdit(readOnly=True)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(self.text)
        lay.addWidget(buttons)
        self.proc = QProcess(self)
        self.proc.setWorkingDirectory(str(options.REPO_ROOT))
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(
            lambda: self.text.appendPlainText(bytes(self.proc.readAllStandardOutput()).decode(errors="replace").rstrip()))
        self.proc.finished.connect(lambda code, _s: self.text.appendPlainText(
            "\nFinished." if code == 0 else f"\nFailed (exit code {code})."))
        self.proc.start(sys.executable, args)

    def reject(self):
        if self.proc.state() != QProcess.NotRunning:
            self.proc.kill()
            self.proc.waitForFinished(3000)
        super().reject()


class MainWindow(QMainWindow):
    def __init__(self, config_dir: Path | None = None):
        """`config_dir` holds presets, auto-saved settings and viewer state (tests pass a temp folder)."""
        super().__init__()
        if config_dir is None:
            config_dir, cache_dir = _xdg("XDG_CONFIG_HOME", ".config"), _xdg("XDG_CACHE_HOME", ".cache")
        else:
            config_dir = Path(config_dir)
            cache_dir = config_dir / "cache"
        self.quick_dir = cache_dir / "quick_check"
        shutil.rmtree(self.quick_dir, ignore_errors=True)  # quick checks from the last session
        self.setWindowTitle("JustKey")
        self.setWindowIcon(QIcon(str(ICON)))
        self.resize(1500, 900)
        self.setAcceptDrops(True)

        self.gpus = gpu.detect_gpus()
        self.gpu = self.gpus[0] if self.gpus else None
        self.startup_warnings = gpu.startup_warnings(self.gpus)
        self._clip_cache: dict[str, gpu.ClipInfo | None] = {}
        self._last_input = None
        self._shown_output = None  # output folder the viewer is comparing against
        self._last_quick = None  # newest quick check job

        self.settings = SettingsPanel(presets_dir=config_dir / "presets",
                                      settings_file=config_dir / "settings.json")
        self.viewer = Viewer(state_file=config_dir / "viewer.ini")
        self.queue = JobQueue(self)
        self.jobs = JobsPanel(self.queue)
        self.setCorner(Qt.BottomLeftCorner, Qt.LeftDockWidgetArea)  # settings keep the full height
        self._build_menus()
        self._dock("Settings", self.settings, Qt.LeftDockWidgetArea, self.settings.preferred_width())
        self.setCentralWidget(self.viewer)  # after the settings, which come first in the tab order
        queue_dock = self._dock("Render queue", self.jobs, Qt.BottomDockWidgetArea, None, self.jobs.controls)

        self.gpu_label = QLabel(self._gpu_text())
        self.statusBar().addPermanentWidget(self.gpu_label)

        self.settings.changed.connect(self._on_settings_changed)
        self.settings.clips_dropped.connect(self.queue_many)
        self.jobs.job_selected.connect(self.show_job)
        self.viewer.debug_toggled.connect(lambda on: self.quick_btn.setEnabled(not on))
        self.viewer.open_requested.connect(self.open_clip)
        self.queue.job_added.connect(lambda _: len(self.queue.jobs()) == 1 and QTimer.singleShot(
            0, self, lambda: self.resizeDocks([queue_dock], [220], Qt.Vertical)))  # the empty queue was one line
        self.queue.job_finished.connect(self._on_job_finished)

        self._warn_timer = QTimer(self, singleShot=True, interval=250)
        self._warn_timer.timeout.connect(self._update_warnings)
        self.viewer.mask_bar.changed.connect(self._warn_timer.start)
        self._update_warnings()
        self.viewer.setFocus()  # arrow keys step frames right away

    # --- layout -----------------------------------------------------------
    def _dock(self, title, widget, area, width, controls=None):
        dock = QDockWidget(title, self)
        dock.setObjectName(title)
        dock.setWidget(widget)
        head, name = QWidget(), QLabel(title)
        head.setProperty("panel", True)
        head.setAttribute(Qt.WA_StyledBackground)
        name.setProperty("heading", True)
        undock = QToolButton(toolTip=f"Move {title} to its own window, or back.")
        undock.setAccessibleName(undock.toolTip())
        theme.set_icon(undock, "undock")
        undock.clicked.connect(lambda: dock.setFloating(not dock.isFloating()))
        lay = QHBoxLayout(head)
        lay.setContentsMargins(14, 8, 8, 8)
        lay.addWidget(name)
        lay.addSpacing(12)
        lay.addWidget(controls or QWidget(), 1)
        lay.addWidget(undock)
        dock.setTitleBarWidget(head)
        dock.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        self.addDockWidget(area, dock)
        if width:
            widget.setMinimumWidth(width)  # narrower would cut controls off
            self.resizeDocks([dock], [width], Qt.Horizontal)
        return dock

    def _build_menus(self):
        bar = QToolBar("Main", self)
        bar.setObjectName("main_toolbar")
        bar.setMovable(False)
        self.addToolBar(bar)
        open_act = QAction("Open clip…", self, shortcut=QKeySequence.Open, triggered=self.open_clip)
        quit_act = QAction("Quit", self, shortcut=QKeySequence.Quit, triggered=self.close)
        out_act = QAction("Open output folder", self, triggered=self.open_output_folder)
        render_act = QAction("Render", self, shortcut="Ctrl+R", triggered=self.queue_current)
        gap = QWidget()
        gap.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

        def button(text, icon, tip, slot, prop=None):
            b = QPushButton(text, toolTip=tip)
            if prop:
                b.setProperty(prop, True)
            theme.set_icon(b, icon)
            b.setIconSize(QSize(18, 18))
            b.clicked.connect(slot)
            return b

        open_btn = button("Open clip…", "clip", "Choose a video file to key (Ctrl+O).", self.open_clip)
        out_btn = button("Open output folder", "folder", "Show the rendered files in the file manager.",
                         self.open_output_folder, "quiet")
        self.quick_btn = button(
            "Quick check", "eye", "Render only the frame shown in the preview, with the current settings, to check "
            "the look fast. The model still loads first (about half a minute).", self.quick_check)
        self.render_btn = button("Render", "play", "Add the current clip and settings to the render queue (Ctrl+R).",
                                 self.queue_current, "primary")
        for w in (open_btn, out_btn, gap, self.quick_btn, self.render_btn):
            bar.addWidget(w)

        m = self.menuBar()
        f = m.addMenu("&File")
        for a in (open_act, render_act, out_act):
            f.addAction(a)
        f.addSeparator()
        f.addAction(quit_act)
        t = m.addMenu("&Tools")
        t.addAction("Download / repair model weights…", lambda: LogDialog(
            "Model weights", [str(options.REPO_ROOT / "scripts/download_weights.py")], self).exec())
        t.addAction("GPU info…", self.show_gpu_info)
        h = m.addMenu("&Help")
        h.addAction("Options reference", lambda: QDesktopServices.openUrl(
            QUrl.fromLocalFile(str(options.REPO_ROOT / "docs/gui/OPTIONS.md"))))
        h.addAction("About JustKey", lambda: QMessageBox.about(
            self, "About JustKey",
            "JustKey — a desktop front end for CorridorKey 2.0.\n"
            "Renders run in a separate worker process using the unmodified infer.py."))

    # --- settings / warnings --------------------------------------------
    def _gpu_text(self):
        if not self.gpu:
            return "No NVIDIA GPU detected"
        return f"{self.gpu.name} — {self.gpu.free_mb / 1024:.1f} of {self.gpu.total_mb / 1024:.1f} GB free"

    def _clip(self, path):
        if not path:
            return None
        if path not in self._clip_cache:
            self._clip_cache[path] = gpu.probe_clip(path)
        return self._clip_cache[path]

    def _on_settings_changed(self, values):
        inp = values.get("input")
        if inp != self._last_input:
            self._last_input = inp
            self.viewer.set_before(inp if inp and Path(inp).exists() else None)
            self.viewer.set_output_dir(None)
            self._shown_output = None
        self._warn_timer.start()

    def _update_warnings(self):
        if self.queue.running() is None:  # during our own render, free VRAM says nothing about the next job
            self.gpus = gpu.detect_gpus()
            self.gpu = self.gpus[0] if self.gpus else None
            self.gpu_label.setText(self._gpu_text())
        values = self._render_values()
        inp = values.get("input")
        clip = self._clip(inp) if inp and Path(inp).exists() else None
        self.settings.set_warnings(self.startup_warnings + gpu.fit_warnings(values, clip, self.gpu))

    # --- queue ------------------------------------------------------------
    def _render_values(self) -> dict:
        """The settings plus the exclusion mask painted on the input clip."""
        values = self.settings.values()
        return dict(values, exclusion=self.viewer.mask_bar.value_for(values.get("input")))

    def queue_current(self):
        values = self._render_values()
        try:
            job = self.queue.add(values)
        except ValueError as e:
            QMessageBox.warning(self, "Can't render yet", str(e))
            return None
        self.statusBar().showMessage(f"Queued {job.name}", 4000)
        return job

    def queue_many(self, paths):
        paths = [p for p in paths if Path(p).exists()]
        if not paths:
            return
        if QMessageBox.question(
                self, "Queue clips",
                f"Queue {len(paths)} clips with the current settings?\n"
                "Each clip is written to its own '<name>_JustKey' folder next to it.") != QMessageBox.Yes:
            return
        base = self.settings.values()
        errors = []
        for p in paths:
            v = dict(base, input=p, output_dir=str(Path(p).parent / f"{clip_name(p)}_JustKey"),
                     hint_first_frame=None, hint_video=None,  # hints belong to one clip
                     exclusion=self.viewer.mask_bar.value_for(p))  # and so does a mask: only its own
            try:
                self.queue.add(v)
            except ValueError as e:
                errors.append(f"{Path(p).name}: {e}")
        if errors:
            QMessageBox.warning(self, "Some clips were not queued", "\n".join(errors))

    def quick_check(self):
        """Queue a one-frame render of the frame on screen: the frame is cut out losslessly first, because
        infer.py can only start at the beginning or the middle of a clip."""
        values = self._render_values()
        inp, frame = values.get("input"), self.viewer.frame()
        if not inp or not Path(inp).exists():
            QMessageBox.warning(self, "Can't check yet", "Choose an input clip first.")
            return None
        name = clip_name(inp)
        work = self.quick_dir / f"{name}_frame{frame + 1}"
        if self._shown_output and Path(self._shown_output).is_relative_to(self.quick_dir):
            self.viewer.set_output_dir(None)  # the previous quick check leaves the preview
            self._shown_output = None
        shutil.rmtree(work, ignore_errors=True)
        QApplication.setOverrideCursor(QCursor(Qt.WaitCursor))
        try:
            clip = extract_frame(inp, frame, work / "input", name)
            hint = values.get("hint_video")
            hint = str(extract_frame(hint, frame, work / "hint", f"{name}_hint")) if hint else None
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as e:
            QMessageBox.warning(self, "Quick check", str(e))
            return None
        finally:
            QApplication.restoreOverrideCursor()
        v = dict(values, input=str(clip), output_dir=str(work / "output"), num_frames=-1, start_mode="begin",
                 hint_video=hint, hint_first_frame=values.get("hint_first_frame") if frame == 0 else None,
                 quick_source=inp, quick_frame=frame)  # a first-frame hint belongs to frame 1 only
        try:
            job = self.queue.add(v, name=f"Quick check: {Path(inp).name}, frame {frame + 1}")
        except ValueError as e:
            QMessageBox.warning(self, "Can't check yet", str(e))
            return None
        self._last_quick = job
        self.statusBar().showMessage(f"Queued {job.name}", 4000)
        return job

    def show_job(self, job):
        if job is None:
            return
        inp = job.values.get("quick_source") or job.values.get("input")
        self.viewer.set_before(inp)
        start = job.values.get("quick_frame")
        if start is None:
            start = next((int(m[1]) for line in job.log
                          if (m := re.search(r"probed \d+ frames.*start=(\d+)", line))), 0)
        has_render = job.state == JobState.DONE or bool(job.outputs)
        self._shown_output = job.values.get("output_dir") if has_render else None
        self.viewer.set_output_dir(self._shown_output, clip_name(inp), start)

    def _on_job_finished(self, job):
        if job.state == JobState.DONE:
            self.statusBar().showMessage(f"Finished {job.name}", 8000)
            if "quick_frame" not in job.values or job is self._last_quick:  # an older quick check stays hidden
                self.show_job(job)
        elif job.state == JobState.FAILED:
            self.statusBar().showMessage(f"{job.name} failed: {job.error}", 15000)

    # --- actions ----------------------------------------------------------
    def open_clip(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open clip", "", options.BY_DEST["input"].file_filter)
        if path:
            self.settings.set_values({"input": path})

    def open_output_folder(self):
        out = self.settings.values().get("output_dir")
        if out and Path(out).exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(out))
        else:
            self.statusBar().showMessage("The output folder doesn't exist yet.", 4000)

    def show_gpu_info(self):
        lines = [f"GPU {g.index}: {g.name}, {g.free_mb} MB free of {g.total_mb} MB" for g in self.gpus]
        QMessageBox.information(self, "GPU info", "\n".join(lines + self.startup_warnings) or "No NVIDIA GPU found.")

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        if len(paths) == 1:
            self.settings.set_values({"input": paths[0]})
        elif paths:
            self.queue_many(paths)

    def closeEvent(self, e):
        if self.queue.running() and QMessageBox.question(
                self, "Quit JustKey", "A render is running. Cancel it and quit?") != QMessageBox.Yes:
            e.ignore()
            return
        self.queue.shutdown()
        self.settings.save_settings()
        self.viewer.release()
        e.accept()


def main(argv=None) -> int:
    argv = list(sys.argv if argv is None else argv)
    smoke = "--smoke" in argv
    clips = [a for a in argv[1:] if not a.startswith("--")]
    app = QApplication.instance() or QApplication(argv)
    app.setApplicationName("JustKey")
    app.setDesktopFileName("justkey")
    app.setWindowIcon(QIcon(str(ICON)))
    theme.install(app)
    win = MainWindow()
    win.show()
    if clips:
        win.settings.set_values({"input": clips[0]})
        if len(clips) > 1:
            QTimer.singleShot(0, lambda: win.queue_many(clips))
    if smoke:  # offscreen launch check: open, settle, quit
        QTimer.singleShot(800, app.quit)
    code = app.exec()
    if smoke:
        win.queue.shutdown()
    return code

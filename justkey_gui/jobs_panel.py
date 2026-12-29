"""Jobs table with queue controls, on top of a JobQueue."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QDialog, QDialogButtonBox, QHBoxLayout,
                               QHeaderView, QLabel, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from justkey_gui.jobs import Job, JobQueue, JobState

QWIDGETSIZE_MAX = 16777215  # Qt's "no maximum", not exported by PySide6
COLUMNS = ("Name", "Status", "Progress", "Frames", "ETA", "Stage")


def fmt_eta(seconds) -> str:
    if seconds is None:
        return ""
    s = int(round(seconds))
    return f"{s // 60}:{s % 60:02d}"


def status_text(job: Job) -> str:
    if job.state == JobState.FAILED:
        return job.error or "Failed"
    if job.state == JobState.RUNNING and job.message.startswith("Cancelling"):
        return job.message
    return job.state.value.capitalize()


class JobDetailsDialog(QDialog):
    def __init__(self, job: Job, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Job {job.id}: {job.name}")
        self.resize(820, 520)
        head = QLabel(f"<b>{status_text(job)}</b>" + (f"<br>{job.message}" if job.state == JobState.RUNNING else ""))
        head.setWordWrap(True)
        head.setTextInteractionFlags(Qt.TextSelectableByMouse)
        parts = []
        if job.warnings:
            parts.append("Warnings:\n" + "\n".join(job.warnings))
        if job.outputs:
            parts.append("Outputs:\n" + "\n".join(job.outputs))
        if job.error_detail:
            parts.append("Error details:\n" + job.error_detail)
        parts.append("Log:\n" + "\n".join(job.log))
        self.text = QPlainTextEdit("\n\n".join(parts))
        self.text.setReadOnly(True)
        self.text.setLineWrapMode(QPlainTextEdit.NoWrap)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(head)
        lay.addWidget(self.text, 1)
        lay.addWidget(buttons)


class JobsPanel(QWidget):
    job_selected = Signal(object)

    def __init__(self, queue: JobQueue, parent=None):
        super().__init__(parent)
        self.setProperty("panel", True)
        self.setAttribute(Qt.WA_StyledBackground)
        self.queue = queue
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setShowGrid(False)
        self.table.setAccessibleName("Render queue")
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(36)
        header = self.table.horizontalHeader()
        header.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        header.setHighlightSections(False)
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        for col, width in ((0, 240), (2, 140)):  # name and progress bar need room
            header.setSectionResizeMode(col, QHeaderView.Interactive)
            self.table.setColumnWidth(col, width)

        self.start_btn = QPushButton("Start queue")
        self.cancel_btn = QPushButton("Cancel")
        self.remove_btn = QPushButton("Remove")
        self.retry_btn = QPushButton("Retry")
        self.details_btn = QPushButton("Details")
        for b, tip in ((self.start_btn, "Render every queued job, one after another."),
                       (self.cancel_btn, "Stop the selected job (a running render is stopped cleanly)."),
                       (self.remove_btn, "Remove the selected job from the list."),
                       (self.retry_btn, "Queue the selected failed or cancelled job again."),
                       (self.details_btn, "Show the full message, output files and log of the selected job.")):
            b.setToolTip(tip)
        self.autostart = QCheckBox("Auto-start")
        self.autostart.setToolTip("Start the next queued job automatically when one finishes.")
        self.autostart.setChecked(queue.autostart)

        self.empty_label = QLabel("Empty. Render adds the open clip here.")
        self.empty_label.setProperty("muted", True)
        self.controls = QWidget()  # the main window moves this row into the dock's title bar
        row = QHBoxLayout(self.controls)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.empty_label)
        self._buttons = (self.start_btn, self.cancel_btn, self.retry_btn, self.remove_btn, self.details_btn)
        for w in self._buttons:
            row.addWidget(w)
        row.addStretch(1)
        row.addWidget(self.autostart)
        lay = QVBoxLayout(self)
        lay.addWidget(self.controls)
        lay.addWidget(self.table, 1)

        self.start_btn.clicked.connect(lambda: (self.autostart.setChecked(True), queue.start()))
        self.cancel_btn.clicked.connect(lambda: self._act(queue.cancel))
        self.remove_btn.clicked.connect(lambda: self._act(queue.remove))
        self.retry_btn.clicked.connect(lambda: self._act(queue.retry))
        self.details_btn.clicked.connect(self.show_details)
        self.autostart.toggled.connect(queue.set_autostart)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        self.table.cellDoubleClicked.connect(lambda *_: self.show_details())
        queue.job_added.connect(self.refresh)
        queue.job_updated.connect(self.refresh)
        queue.job_finished.connect(self._finished)
        self.refresh()

    def selected_job(self) -> Job | None:
        rows = self.table.selectionModel().selectedRows()
        jobs = self.queue.jobs()
        return jobs[rows[0].row()] if rows and rows[0].row() < len(jobs) else None

    def refresh(self, *_):
        jobs = self.queue.jobs()
        self.table.setRowCount(len(jobs))
        for r, job in enumerate(jobs):
            frames = f"{job.done_frames}/{job.total_frames}" if job.total_frames else ""
            stage = job.message if job.state == JobState.RUNNING else ""
            for c, text in ((0, job.name), (1, status_text(job)), (3, frames),
                            (4, fmt_eta(job.eta_s) if job.state == JobState.RUNNING else ""), (5, stage)):
                item = self.table.item(r, c) or QTableWidgetItem()
                item.setText(text)
                item.setToolTip(text)
                if self.table.item(r, c) is None:
                    self.table.setItem(r, c, item)
            bar = self.table.cellWidget(r, 2)
            if bar is None:
                bar = QProgressBar()
                bar.setRange(0, 1000)
                bar.setTextVisible(True)
                self.table.setCellWidget(r, 2, bar)
            bar.setValue(int(job.fraction * 1000))
            bar.setFormat(f"{job.fraction * 100:.0f}%")
        self._show_empty(not jobs)
        self._update_buttons()

    def _show_empty(self, empty: bool):
        """An empty queue is one line: no table, and no buttons that need a job."""
        self.empty_label.setVisible(empty)
        for w in (self.table, *self._buttons):
            w.setVisible(not empty)
        self.layout().setContentsMargins(12, 0, 12, 0 if empty else 12)
        self.setMaximumHeight(self.minimumSizeHint().height() if empty else QWIDGETSIZE_MAX)

    def show_details(self):
        job = self.selected_job()
        if job is not None:
            JobDetailsDialog(job, self).exec()

    def _act(self, fn):
        job = self.selected_job()
        if job is not None:
            try:
                fn(job.id)
            except ValueError as e:
                QMessageBox.warning(self, "Can't do that", str(e))
            self.refresh()

    def _selection_changed(self):
        self._update_buttons()
        job = self.selected_job()
        if job is not None:
            self.job_selected.emit(job)

    def _finished(self, job):
        self.refresh()
        if self.selected_job() is job:
            self.job_selected.emit(job)

    def _update_buttons(self):
        job = self.selected_job()
        state = job.state if job else None
        self.cancel_btn.setEnabled(state in (JobState.QUEUED, JobState.RUNNING))
        self.remove_btn.setEnabled(job is not None and state != JobState.RUNNING)
        self.retry_btn.setEnabled(state in (JobState.FAILED, JobState.CANCELLED))
        self.details_btn.setEnabled(job is not None)
        self.start_btn.setEnabled(self.queue.running() is None
                                  and any(j.state == JobState.QUEUED for j in self.queue.jobs()))

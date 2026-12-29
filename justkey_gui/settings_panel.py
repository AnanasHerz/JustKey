"""Settings panel: one generated control per entry in options.OPTIONS."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QFrame, QGridLayout, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMessageBox,
                               QPushButton, QScrollArea, QSizePolicy, QSlider, QSpinBox, QToolButton,
                               QVBoxLayout, QWidget)

from . import gpu, options

# Readable names for choice values (anything missing is shown as-is).
CHOICE_NAMES = {
    "alpha": "Alpha matte", "fg": "Foreground", "checker": "Checker preview", "cutout": "Cutout RGBA",
    "video": "Video", "exr": "EXR", "half": "Half (16-bit)", "float": "Float (32-bit)",
    "auto": "Auto", "manual": "Manual", "begin": "Beginning", "middle": "Middle",
    "random_middle": "Random, near the middle",
    "prores_ks": "ProRes 4444 (.mov)", "libx264": "H.264 (.mp4)", "libx265": "H.265 (.mp4)",
}
MAX_SLIDER_STEPS = 2000  # wider ranges (seed, frame limit, fps) get a spin box only


def _settings_only(values: dict) -> dict:
    return {k: v for k, v in values.items() if k not in options.PER_CLIP}


def _safe_name(name: str) -> str:
    return re.sub(r"[^\w\- ]+", "_", name).strip(" _") or "preset"


def _section(title: str, collapsed: bool, card: bool = True) -> tuple[QWidget, QFormLayout]:
    """A clickable arrow header that shows/hides a form underneath."""
    box = QFrame()
    box.setProperty("card", card)
    lay = QVBoxLayout(box)
    lay.setSpacing(0)
    lay.setContentsMargins(*(4, 4, 4, 4) if card else (0, 0, 0, 0))
    head = QToolButton(text=title.replace("&", "&&"), checkable=True)  # no mnemonic
    head.setProperty("section", True)
    head.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
    head.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    head.setToolTip(f"Show or hide the {title} settings.")
    body = QWidget()
    form = QFormLayout(body)
    form.setContentsMargins(*(10, 2, 10, 8) if card else (0, 2, 0, 0))
    form.setVerticalSpacing(10)

    def toggle(on):
        head.setArrowType(Qt.DownArrow if on else Qt.RightArrow)
        body.setVisible(on)

    head.toggled.connect(toggle)
    head.setChecked(not collapsed)
    toggle(not collapsed)
    lay.addWidget(head)
    lay.addWidget(body)
    return box, form


class _PathEdit(QLineEdit):
    """Line edit that takes a single dropped file/folder; multi-file drops go up to the panel."""

    @staticmethod
    def _one_path(e):
        urls = e.mimeData().urls()
        return urls[0].toLocalFile() if len(urls) == 1 and urls[0].isLocalFile() else None

    def dragEnterEvent(self, e):
        if self._one_path(e):
            e.acceptProposedAction()
        elif e.mimeData().hasUrls():
            e.ignore()  # Qt then offers the drag to the parent panel
        else:
            super().dragEnterEvent(e)

    def dragMoveEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
        else:
            super().dragMoveEvent(e)

    def dropEvent(self, e):
        path = self._one_path(e)
        if path:
            self.setText(path)
            e.acceptProposedAction()
        else:
            super().dropEvent(e)


class SettingsPanel(QWidget):
    changed = Signal(dict)
    clips_dropped = Signal(list)

    def __init__(self, parent=None, presets_dir: Path | None = None, settings_file: Path | None = None):
        """`settings_file`: where the current settings are saved automatically (None = no auto-save)."""
        super().__init__(parent)
        self.setProperty("panel", True)
        self.setAttribute(Qt.WA_StyledBackground)
        config = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
        self.presets_dir = Path(presets_dir) if presets_dir else config / "justkey" / "presets"
        self.settings_file = Path(settings_file) if settings_file else None
        self._save_timer = QTimer(self, singleShot=True, interval=500)
        self._save_timer.timeout.connect(self.save_settings)
        self._controls: dict[str, QWidget] = {}
        self._rows: dict[str, QWidget] = {}
        self._labels: dict[str, QLabel] = {}
        self._sliders: dict[str, QSlider] = {}
        self._multi: dict[str, dict[str, QCheckBox]] = {}
        self._quiet = False
        self._auto_out = None  # output_dir value we filled in ourselves
        self._input_off = options.input_disables(None)  # frame-folder options this input greys out
        self.setAcceptDrops(True)

        top = QHBoxLayout()
        self._preset_box = QComboBox(placeholderText="Presets")
        self._preset_box.setAccessibleName("Presets")
        self._preset_box.setToolTip("Load saved settings. Clip-specific fields (input, output, hints) are kept.")
        self._preset_box.textActivated.connect(self._choose_preset)
        top.addWidget(self._preset_box, 1)
        for text, slot, tip in (("Save…", self._ask_save, "Save the current settings as a preset."),
                                ("Delete", self._ask_delete, "Delete the selected preset."),
                                ("Reset", self._ask_reset,
                                 "Reset to defaults: put every setting back (keeps the clip and hints).")):
            b = QPushButton(text, toolTip=tip)
            b.setProperty("quiet", slot != self._ask_save)
            b.clicked.connect(slot)
            top.addWidget(b)
            if text == "Delete":
                b.setEnabled(False)
                self._preset_box.currentIndexChanged.connect(lambda i, b=b: b.setEnabled(i >= 0))

        self._warnings = QLabel(objectName="warnings", wordWrap=True)
        self._warnings.hide()

        body = QWidget()
        body.setProperty("panel", True)
        body_lay = QVBoxLayout(body)
        body_lay.setContentsMargins(0, 0, 4, 0)
        body_lay.setSpacing(10)
        self._section_bodies = []
        for key, title, advanced in options.GROUPS:
            sec, form = _section(title, collapsed=advanced)
            self._section_bodies.append(form.parentWidget())
            more = None
            for o in (o for o in options.OPTIONS if o.group == key):
                target = form
                if o.advanced and not advanced:
                    if more is None:
                        more_sec, more = _section("More…", collapsed=True, card=False)
                        self._section_bodies.append(more.parentWidget())
                        form.addRow(more_sec)
                    target = more
                self._add_option(o, target)
            body_lay.addWidget(sec)
        body_lay.addStretch(1)
        scroll = QScrollArea(widgetResizable=True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(body)
        self._scroll = scroll

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 4, 8, 12)
        lay.setSpacing(10)
        lay.addLayout(top)
        lay.addWidget(self._warnings)
        lay.addWidget(scroll, 1)
        scroll.setFocusPolicy(Qt.NoFocus)  # Tab goes straight to the controls
        for dest, slider in self._sliders.items():
            self.setTabOrder(self._controls[dest], slider)  # the number sits above its slider

        # Wheel over a control scrolls the panel unless the control was clicked first.
        for w in [w for t in (QSpinBox, QDoubleSpinBox, QSlider, QComboBox) for w in self.findChildren(t)]:
            w.setFocusPolicy(Qt.StrongFocus)
            w.installEventFilter(self)

        self._refresh_presets()
        self.set_values(options.defaults())
        self._load_settings()
        if self.settings_file:
            self.changed.connect(lambda _: self._save_timer.start())

    def preferred_width(self) -> int:
        """Width that fits every row, collapsed sections included, in the current font and style."""
        top = self._scroll.widget()

        def needed(w):  # a widget's own width hint plus the margins of every layout around it
            width = w.sizeHint().width()
            while w is not top:
                w = w.parentWidget()
                m = w.layout().contentsMargins() if w.layout() else None
                width += m.left() + m.right() if m else 0
            return width

        content = max([top.sizeHint().width()] + [needed(b) for b in self._section_bodies])
        m = self.layout().contentsMargins()
        return (content + self._scroll.verticalScrollBar().sizeHint().width() + 2 * self._scroll.frameWidth()
                + m.left() + m.right() + 4)

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Wheel and not obj.hasFocus():
            QApplication.sendEvent(self._scroll.verticalScrollBar(), event)
            return True
        return super().eventFilter(obj, event)

    # --- building ---------------------------------------------------------
    def _add_option(self, o: options.Option, form: QFormLayout):
        label = QLabel(o.label, toolTip=o.tooltip)
        row = QWidget(toolTip=o.tooltip)
        rows = QVBoxLayout(row)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.setSpacing(4)
        h = QHBoxLayout()
        k = o.kind
        stacked = k in ("path", "file", "dir", "multi")  # label above, so the control gets the full width
        if stacked:
            rows.addWidget(label)
        rows.addLayout(h)
        if k in ("float", "int"):
            w, slider = self._number(o)
            w.valueChanged.connect(self._on_edit)
            if slider:  # label and number on one line, the slider full width below
                stacked = True
                h.addWidget(label, 1)
                rows.addWidget(slider)
            else:
                h.addStretch(1)
        elif k in ("bool", "fixed"):
            w = QCheckBox(o.label)  # text right of the box, like the Outputs checkboxes
            label.setText("")
            if k == "fixed":
                w.setChecked(True)
                w.setEnabled(False)
            w.toggled.connect(self._on_edit)
        elif k == "choice":
            w = QComboBox()
            for c in o.choices:
                w.addItem(CHOICE_NAMES.get(c, c), c)
            w.currentIndexChanged.connect(self._on_edit)
        elif k == "edit_choice":
            w = QComboBox(editable=True)
            w.addItems(o.choices)
            w.currentTextChanged.connect(self._on_edit)
        elif k == "multi":
            w = QWidget()
            grid = QGridLayout(w)
            grid.setContentsMargins(0, 0, 0, 0)
            self._multi[o.dest] = {}
            for i, c in enumerate(o.choices):
                cb = QCheckBox(CHOICE_NAMES.get(c, c))
                cb.toggled.connect(self._on_edit)
                grid.addWidget(cb, i // 2, i % 2)
                self._multi[o.dest][c] = cb
        else:  # text, path, file, dir
            w = QLineEdit() if k == "text" else _PathEdit()
            if o.dest == "input":  # connected first so output_dir is filled before `changed` fires
                w.textChanged.connect(self._autofill_output)
                w.textChanged.connect(self._follow_input)
            w.textChanged.connect(self._on_edit)
        w.setToolTip(o.tooltip)
        if o.dest == "hann_chunk":
            pick = QComboBox(placeholderText="Window presets", toolTip="Fill in window size and step together.")
            pick.setAccessibleName("Window presets")
            pick.addItems(list(options.HANN_PRESETS))
            pick.textActivated.connect(lambda name: self.set_values(
                dict(zip(("hann_chunk", "hann_stride"), options.HANN_PRESETS[name]))))
            rows.addWidget(pick)
        h.addWidget(w, 0 if k in ("float", "int") else 1)
        if k in ("path", "file", "dir"):
            buttons = ([("File…", False), ("Folder…", True)] if k == "path"
                       else [("Browse…", k == "dir")])
            for text, folder in buttons:
                b = QPushButton(text, toolTip=f"Choose a {'folder' if folder else 'file'} for {o.label}.")
                b.setAccessibleName(f"{o.label}: {text}")
                b.clicked.connect(lambda _=False, w=w, o=o, folder=folder: self._browse(w, o, folder))
                h.addWidget(b)
        if o.dest == "hint_quality":  # quick buttons on their own line, they're wide
            quick = QHBoxLayout()
            for name, val in options.HINT_QUALITY_PRESETS.items():
                b = QPushButton(name, toolTip=f"Set hint trust to {val}")
                b.clicked.connect(lambda _=False, val=val: self.set_values({"hint_quality": val}))
                quick.addWidget(b)
            rows.addLayout(quick)
        label.setBuddy(w)
        if stacked or not label.text():
            form.addRow(row)
        else:
            form.addRow(label, row)
        self._controls[o.dest], self._rows[o.dest], self._labels[o.dest] = w, row, label

    def _number(self, o: options.Option):
        """Spin box, plus a synced slider when the range is small enough (else None)."""
        slider = None
        if o.kind == "float":
            step = o.step or 0.01
            spin = QDoubleSpinBox()
            spin.setDecimals(o.decimals)  # before setRange, or the range gets rounded
            spin.setRange(o.minimum, o.maximum)
        else:
            step = int(o.step or 1)
            spin = QSpinBox()
            spin.setRange(int(o.minimum), int(o.maximum))
        spin.setSingleStep(step)
        if o.dest == "num_frames":
            spin.setSpecialValueText("All")
        n = round((o.maximum - o.minimum) / step)
        if n <= MAX_SLIDER_STEPS:
            slider = QSlider(Qt.Horizontal, toolTip=o.tooltip)
            slider.setAccessibleName(o.label)
            slider.setRange(0, n)
            lo, cast = o.minimum, (float if o.kind == "float" else int)
            slider.valueChanged.connect(lambda i: spin.setValue(cast(lo + i * step)))

            def follow(v):  # silent, so a typed off-grid value isn't snapped by the slider
                slider.blockSignals(True)
                slider.setValue(round((v - lo) / step))
                slider.blockSignals(False)

            spin.valueChanged.connect(follow)
            self._sliders[o.dest] = slider
        return spin, slider

    def _browse(self, edit: QLineEdit, o: options.Option, folder: bool):
        start = edit.text() or str(Path.home())
        if folder:
            path = QFileDialog.getExistingDirectory(self, o.label, start)
        else:
            path = QFileDialog.getOpenFileName(self, o.label, start, o.file_filter)[0]
        if path:
            edit.setText(path)

    # --- values -----------------------------------------------------------
    def control(self, dest: str) -> QWidget:
        return self._controls.get(dest)  # None for unknown dests (test_coverage relies on it)

    def _get(self, o: options.Option):
        w, k = self._controls[o.dest], o.kind
        if k == "float":
            return round(w.value(), o.decimals)
        if k == "int":
            return w.value()
        if k in ("bool", "fixed"):
            return w.isChecked()
        if k == "choice":
            return w.currentData()
        if k == "multi":
            return sorted(c for c, cb in self._multi[o.dest].items() if cb.isChecked())
        text = (w.currentText() if k == "edit_choice" else w.text()).strip()
        return text or None

    def _set(self, o: options.Option, v):
        w, k = self._controls[o.dest], o.kind
        if k in ("float", "int"):
            v = o.initial if v is None else v
            if v is not None:
                w.setValue(float(v) if k == "float" else int(v))
        elif k == "bool":
            w.setChecked(bool(v))
        elif k == "choice":
            i = w.findData(v)
            if i >= 0:
                w.setCurrentIndex(i)
        elif k == "multi":
            for c, cb in self._multi[o.dest].items():
                cb.setChecked(c in (v or ()))
        elif k == "edit_choice":
            w.setCurrentText("" if v is None else str(v))
        elif k != "fixed":
            w.setText("" if v is None else str(v))

    def values(self) -> dict:
        return {o.dest: self._get(o) for o in options.OPTIONS}

    def set_values(self, values: dict) -> list[str]:
        """Apply what fits; returns the dests whose value was unusable (left unchanged)."""
        bad = []
        self._quiet = True
        try:
            for o in options.OPTIONS:
                if o.dest in values:
                    try:
                        self._set(o, values[o.dest])
                    except (TypeError, ValueError, AttributeError, OverflowError):
                        bad.append(o.dest)
        finally:
            self._quiet = False
        self._on_edit()
        return bad

    def reset_to_defaults(self):
        self.set_values(_settings_only(options.defaults()))
        self._preset_box.setCurrentIndex(-1)  # a preset that was loaded stays saved, it's just not current

    def _ask_reset(self):
        current = self.settings()
        if (current != _settings_only(options.defaults()) and not self.saved_as_preset(current)
                and QMessageBox.question(self, "Reset to defaults",
                                         "Your current settings aren't saved as a preset and will be lost.\n"
                                         "Reset to defaults anyway?") != QMessageBox.Yes):
            return
        self.reset_to_defaults()

    def settings(self) -> dict:
        """The current values without the clip-specific ones (what presets and auto-save store)."""
        return _settings_only(self.values())

    def saved_as_preset(self, values: dict) -> bool:
        for name in self.preset_names():
            try:
                data = json.loads(self._preset_path(name).read_text())
            except (OSError, ValueError):
                continue
            if isinstance(data, dict) and _settings_only(data) == values:
                return True
        return False

    # --- auto-save ----------------------------------------------------------
    def save_settings(self):
        """Write the current settings to settings_file (atomically; skipped when nothing changed)."""
        if not self.settings_file:
            return
        self._save_timer.stop()
        text = json.dumps(self.settings(), indent=2)
        try:
            if self.settings_file.exists() and self.settings_file.read_text() == text:
                return
            self.settings_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.settings_file.with_suffix(".tmp")
            tmp.write_text(text)
            tmp.replace(self.settings_file)
        except OSError:
            pass  # best effort: the next change tries again

    def _load_settings(self):
        if not (self.settings_file and self.settings_file.exists()):
            return
        try:
            data = json.loads(self.settings_file.read_text())
        except (OSError, ValueError):
            return  # unreadable: start from the defaults
        if isinstance(data, dict):
            self.set_values({k: v for k, v in _settings_only(data).items() if k in options.BY_DEST})

    def _on_edit(self, *_):
        if self._quiet:
            return
        vals = self.values()
        for dest, row in self._rows.items():
            on = options.is_enabled(dest, vals) and dest not in self._input_off
            row.setEnabled(on)
            self._labels[dest].setEnabled(on)
        self.changed.emit(vals)

    def _autofill_output(self, text: str):
        out = self._controls["output_dir"]
        if not text.strip() or out.text().strip() not in ("", self._auto_out):
            return
        src = Path(text.strip())
        self._auto_out = str(src.parent / f"{src.stem}_JustKey")
        out.blockSignals(True)  # the input's own change notification covers this edit
        out.setText(self._auto_out)
        out.blockSignals(False)

    def _follow_input(self, text: str):
        """Grey out the frame-folder options this input doesn't use; show a video's own frame rate."""
        inp = text.strip()
        self._input_off = options.input_disables(inp)
        info = gpu.probe_clip(inp) if inp and Path(inp).is_file() else None
        if info and info.frames > 1 and info.fps:
            spin = self._controls["frame_dir_fps"]
            spin.blockSignals(True)  # the input's own change notification covers this edit
            spin.setValue(info.fps)
            spin.blockSignals(False)

    def set_warnings(self, warnings: list[str]):
        self._warnings.setText("\n".join(f"• {w}" for w in warnings))
        self._warnings.setVisible(bool(warnings))

    # --- drag and drop ----------------------------------------------------
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        if len(paths) == 1:
            self.set_values({"input": paths[0]})
        elif paths:
            self.clips_dropped.emit(paths)
        e.acceptProposedAction()

    # --- presets ----------------------------------------------------------
    def _preset_path(self, name: str) -> Path:
        return self.presets_dir / f"{_safe_name(name)}.json"

    def preset_names(self) -> list[str]:
        return sorted(p.stem for p in self.presets_dir.glob("*.json"))

    def save_preset(self, name: str) -> Path:
        path = self._preset_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.settings(), indent=2))
        self._refresh_presets(path.stem)
        return path

    def load_preset(self, name: str):
        data = json.loads(self._preset_path(name).read_text())
        if not isinstance(data, dict):
            raise ValueError("the file is not a JustKey preset")
        bad = self.set_values({k: v for k, v in data.items() if k not in options.PER_CLIP})
        if bad:
            raise ValueError(f"these settings had unusable values and were left unchanged: {', '.join(bad)}")

    def delete_preset(self, name: str):
        self._preset_path(name).unlink(missing_ok=True)
        self._refresh_presets()

    def _refresh_presets(self, select: str | None = None):
        self._preset_box.clear()
        self._preset_box.addItems(self.preset_names())
        self._preset_box.setCurrentIndex(self._preset_box.findText(select) if select else -1)

    def _choose_preset(self, name: str):
        try:
            self.load_preset(name)
        except (OSError, ValueError, TypeError) as e:
            QMessageBox.warning(self, "Preset", f"Couldn't load preset '{name}':\n{e}")

    def _ask_save(self):
        name, ok = QInputDialog.getText(self, "Save preset", "Preset name:",
                                        text=self._preset_box.currentText())
        if ok and name.strip():
            self.save_preset(name)

    def _ask_delete(self):
        name = self._preset_box.currentText()
        if name and QMessageBox.question(self, "Delete preset", f"Delete preset '{name}'?") == QMessageBox.Yes:
            self.delete_preset(name)

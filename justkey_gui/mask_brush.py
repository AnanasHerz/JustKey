"""Exclusion brush: paint the parts of a clip that must never be keyed.

Every clip has one mask, used for all of its frames. Strokes are kept in source-image pixels, so zoom, pan,
preview resolution and view mode don't matter. The render side is exclusion.py.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSizePolicy, QSlider, QWidget

from . import exclusion

OVERLAY = QColor(255, 45, 85, 160)
MIN_SIZE, MAX_SIZE, DEFAULT_SIZE = 4, 1000, 120  # brush diameter in source pixels


class ClipMask:
    """The strokes on one clip. A stroke is [diameter, [[x, y], ...]]."""

    def __init__(self, width: int, height: int):
        self.width, self.height = width, height
        self._states, self._at = [[]], 0  # the stroke list after every step; a reset is just an empty one
        self._live = None
        self.raster = np.zeros((height, width), np.uint8)
        self.overlay = QImage(self.raster.data, width, height, width, QImage.Format_Indexed8)  # shares the pixels
        self.overlay.setColorTable([0, OVERLAY.rgba()])

    @property
    def strokes(self) -> list:
        return self._states[self._at]

    def is_empty(self) -> bool:
        return not self.strokes and self._live is None

    def begin(self, x: float, y: float, size: int):
        self.end()
        self._live = [int(size), [[round(x), round(y)]]]
        exclusion.draw_stroke(self.raster, self._live)

    def extend(self, x: float, y: float):
        if self._live:
            size, points = self._live
            if math.dist(points[-1], (x, y)) >= size / 20:  # finer steps don't show and slow undo down
                points.append([round(x), round(y)])
                exclusion.draw_stroke(self.raster, [size, points[-2:]])

    def end(self):
        if self._live:
            stroke, self._live = self._live, None
            self._push([*self.strokes, stroke])

    def reset(self):
        self.end()
        if self.strokes:
            self._push([])
            self.raster[:] = 0

    def _push(self, strokes: list):
        self._states[self._at + 1:] = [strokes]
        self._at += 1

    def can_undo(self) -> bool:
        return self._at > 0

    def can_redo(self) -> bool:
        return self._at < len(self._states) - 1

    def undo(self):
        self._go(-1)

    def redo(self):
        self._go(1)

    def _go(self, step: int):
        self.end()
        self._at = min(max(self._at + step, 0), len(self._states) - 1)
        self.raster[:] = exclusion.rasterize(self.value())

    def value(self) -> dict:
        """What a render job stores: independent of later painting."""
        return {"size": [self.width, self.height], "strokes": copy.deepcopy(self.strokes)}


class MaskBar(QWidget):
    """The brush controls, plus the painting the viewer's canvas hands over."""
    changed = Signal()  # the strokes of the clip on screen changed

    def __init__(self, viewer):
        super().__init__(viewer)
        self.viewer = viewer
        self._masks: dict[str, ClipMask] = {}
        self._painting: tuple[ClipMask, QRectF] | None = None  # the stroke's mask and the image half it began on
        self._cursor: QPointF | None = None

        def button(text, name, tip, slot):
            b = QPushButton(text)
            b.setObjectName(name)
            b.setAccessibleName(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            return b

        self.toggle = button("Exclude brush", "brushToggle",
                             "Paint over anything that is not green screen: it is cut out of every frame and "
                             "never reaches the keyer.\nWhile the brush is on, dragging paints and the wipe line "
                             "stays put. Ctrl + mouse wheel still zooms and the middle button still pans.",
                             lambda: self.refresh())
        self.toggle.setCheckable(True)
        self.size_slider = QSlider(Qt.Horizontal)
        self.size_slider.setObjectName("brushSize")
        self.size_slider.setAccessibleName("Brush size")
        self.size_slider.setToolTip("Brush size in pixels of the clip. Keys: [ smaller, ] bigger.")
        self.size_slider.setRange(MIN_SIZE, MAX_SIZE)
        self.size_slider.setValue(DEFAULT_SIZE)
        self.size_slider.setMaximumWidth(220)
        self.size_slider.valueChanged.connect(self._size_changed)
        self._size_label = QLabel(f"{DEFAULT_SIZE} px")
        self._size_label.setObjectName("brushSizeLabel")
        self._size_label.setMinimumWidth(self._size_label.fontMetrics().horizontalAdvance(f"{MAX_SIZE} px"))
        self.undo_btn = button("Undo", "brushUndo", "Undo the last brush stroke or reset (Ctrl+Z).",
                               lambda: self._step(ClipMask.undo))
        self.redo_btn = button("Redo", "brushRedo", "Redo the stroke you just undid (Ctrl+Shift+Z).",
                               lambda: self._step(ClipMask.redo))
        self.reset_btn = button("Reset mask", "brushReset", "Remove every stroke from this clip. Undo brings them back.",
                                lambda: self._step(ClipMask.reset))
        self._status = QLabel()
        self._status.setObjectName("brushStatus")
        self._status.setProperty("muted", True)
        self._status.setToolTip("Only the box around the unpainted area is keyed. Paint right up to the edges of the "
                                "picture to make that box smaller and the render faster.")
        self._status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)  # never widens the window
        # Not QPushButton.setShortcut: that animates the button and drops quickly repeated Ctrl+Z presses.
        QShortcut(QKeySequence("Ctrl+Z"), viewer, self.undo_btn.click)
        QShortcut(QKeySequence("Ctrl+Shift+Z"), viewer, self.redo_btn.click)
        self._size_keys = [QShortcut(QKeySequence("["), viewer, lambda: self._scale_size(1 / 1.2)),
                           QShortcut(QKeySequence("]"), viewer, lambda: self._scale_size(1.2))]

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        for w in (self.toggle, QLabel("Brush size"), self.size_slider, self._size_label,
                  self.undo_btn, self.redo_btn, self.reset_btn):
            lay.addWidget(w, 1 if w is self.size_slider else 0)
        lay.addWidget(self._status, 2)
        self.setObjectName("brushBar")

    # --- masks --------------------------------------------------------------
    def value_for(self, path: str | None) -> dict | None:
        """The mask painted on this clip, for a render job; None when nothing is painted."""
        mask = self._masks.get(str(Path(path))) if path else None
        return mask.value() if mask and mask.strokes else None

    def _source(self):
        src = self.viewer._pair()[0]
        return src if src and not src.error else None

    def _mask(self, create: bool = False) -> ClipMask | None:
        """The mask of the clip on screen."""
        src = self._source()
        if src is None:
            return None
        if src.path not in self._masks and create:
            if src.files and not src.size[0]:  # frame folders don't know their size yet
                img = cv2.imread(str(src.files[0]), cv2.IMREAD_UNCHANGED)
                if img is None:
                    return None
                src.size = (img.shape[1], img.shape[0])
            self._masks[src.path] = ClipMask(*src.size)
        return self._masks.get(src.path)

    def _step(self, action):
        mask = self._mask()
        if mask:
            action(mask)
            self._strokes_changed()

    def _strokes_changed(self):
        self.refresh()
        self.changed.emit()

    def refresh(self):
        """Bring the controls in line with the clip on screen."""
        self.toggle.setEnabled(self._source() is not None)
        for key in self._size_keys:
            key.setEnabled(self.active())  # with the brush off, [ and ] are ordinary text
        mask = self._mask(create=self.active())
        self.undo_btn.setEnabled(bool(mask and mask.can_undo()))
        self.redo_btn.setEnabled(bool(mask and mask.can_redo()))
        self.reset_btn.setEnabled(bool(mask and mask.strokes))
        if mask and mask.strokes:
            box = exclusion.crop_box(mask.raster)
            left = (box[1] - box[0]) * (box[3] - box[2]) / mask.raster.size if box else 0
            self._status.setText(f"{mask.raster.mean():.0%} cut out, keying {left:.0%}" if box
                                 else "All painted, nothing to key")
        else:
            self._status.setText("Paint what isn't green screen" if self.active() else "")
        if not self.active():
            self._cursor = None
        self.viewer._canvas.unsetCursor()
        self.viewer._canvas.update()

    # --- brush size -----------------------------------------------------------
    def _size_changed(self, value: int):
        self._size_label.setText(f"{value} px")
        self.viewer._canvas.update()

    def _scale_size(self, factor: float):
        old = self.size_slider.value()
        self.size_slider.setValue(max(round(old * factor), old + 1) if factor > 1 else min(round(old * factor), old - 1))

    # --- painting: the canvas forwards its events here --------------------------
    def active(self) -> bool:
        return self.toggle.isChecked() and self._source() is not None

    def _halves(self, target: QRectF) -> list[QRectF]:
        """Where the full frame is drawn inside the canvas image: twice in side by side."""
        split = self.viewer._split_at
        if self.viewer.mode() != "side_by_side" or split is None:
            return [target]
        left = QRectF(target)
        left.setWidth(target.width() * split)
        right = QRectF(target)
        right.setLeft(left.right())
        return [left, right]

    @staticmethod
    def _to_source(mask: ClipMask, half: QRectF, pos: QPointF) -> tuple[float, float]:
        return ((pos.x() - half.left()) / half.width() * mask.width,
                (pos.y() - half.top()) / half.height() * mask.height)

    def press(self, canvas, pos: QPointF):
        mask = self._mask(create=True)
        if mask is None or canvas.target.width() <= 0:
            return
        halves = self._halves(canvas.target)
        half = halves[-1] if pos.x() >= halves[-1].left() else halves[0]
        self._painting = (mask, half.translated(-canvas.target.topLeft()))
        mask.begin(*self._to_source(mask, half, pos), self.size_slider.value())
        self.hover(canvas, pos)

    def move(self, canvas, pos: QPointF):
        if self._painting:
            mask, half = self._painting
            mask.extend(*self._to_source(mask, half.translated(canvas.target.topLeft()), pos))
        self.hover(canvas, pos)

    def release(self):
        if self._painting:
            self._painting[0].end()
            self._painting = None
            self._strokes_changed()

    def hover(self, canvas, pos: QPointF | None):
        self._cursor = pos
        canvas.update()

    def paint(self, p: QPainter, canvas):
        """Overlay and brush cursor, on top of the frame the canvas just drew."""
        mask = self._mask()
        if mask is None:
            return
        halves = self._halves(canvas.target)
        show = halves
        if not self.active():  # let the rendered side be judged without the overlay
            if self.viewer.mode() == "after":
                show = []
            elif self.viewer._split_at is not None:
                show = [halves[0]]
        p.save()
        if not self.active() and self.viewer.mode() == "wipe" and self.viewer._split_at is not None:
            clip = QRectF(canvas.target)
            clip.setWidth(clip.width() * self.viewer._split_at)
            p.setClipRect(clip)
        for half in () if mask.is_empty() else show:
            p.drawImage(half, mask.overlay)
        p.restore()
        if self.active() and self._cursor is not None:
            r = self.size_slider.value() / 2 * halves[0].width() / mask.width
            p.setRenderHint(QPainter.Antialiasing)
            p.setBrush(Qt.NoBrush)
            for colour, width in ((QColor(0, 0, 0), 3), (QColor(255, 255, 255), 1)):  # visible on any footage
                p.setPen(QPen(colour, width))
                p.drawEllipse(self._cursor, r, r)

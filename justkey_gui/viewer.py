"""Preview / comparison viewer: the source clip against a rendered output. Display only, never inference."""
import os

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"  # must be set before cv2 is imported so EXR frames load

import re
import subprocess
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from . import options, theme
from .mask_brush import MaskBar
from .worker import clip_name as _clip_name
from PySide6.QtCore import QObject, QPoint, QPointF, QRect, QRectF, QSettings, QSize, QSizeF, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QGuiApplication, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
                               QLabel, QMenu, QPushButton, QSizePolicy, QSlider, QSpinBox, QToolButton,
                               QVBoxLayout, QWidget, QWidgetAction)

MODES = ("wipe", "side_by_side", "before", "after")
MODE_LABELS = ("Wipe", "Side by side", "Before only", "After only")
MODE_TIPS = ("Before and after in one image: drag the split line to compare.", "Before and after next to each other.",
             "Show only the original clip.", "Show only the rendered result.")
IMAGE_EXTS = {".exr", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
KIND_LABELS = {"fg": "Foreground", "alpha": "Alpha", "checker": "Checker", "cutout": "Cutout"}  # dropdown order
MAX_WIDTH = 1920  # full-quality frames
PROXY_WIDTH = 960  # scrub / playback frames, decoded once in the background
CACHE_SIZE = 16
SHARP_DELAY_MS = 150  # the frame must stay put this long before its full-quality version loads
SPLIT_GRAB_PX = 10  # how close the mouse must be to the wipe border to drag it
MAX_ZOOM = 16.0
FMT = QImage.Format_ARGB32_Premultiplied  # composed frames keep alpha so the canvas checkerboard shows through
HINT = "Drop a clip or render one to preview it here."
DEBUG_KINDS = {"raw": "Raw footage", "rendered": "Rendered footage"}


def _srgb(x):
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def _to8(img: np.ndarray, max_width: int = MAX_WIDTH) -> np.ndarray:
    """A cv2 frame (grey / BGR / BGRA; uint8, uint16 or float) -> uint8 BGR, or BGRA with straight alpha,
    at most max_width wide."""
    h, w = img.shape[:2]
    if w > max_width:
        img = cv2.resize(img, (max_width, round(h * max_width / w)), interpolation=cv2.INTER_AREA)
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[:, :, 0]
    if img.dtype != np.uint8:
        if img.dtype == np.uint16:
            f = img.astype(np.float32) / 65535
        else:  # EXR: scene-linear float
            f = np.clip(np.nan_to_num(img.astype(np.float32)), 0, 1)
            if f.ndim == 3:  # colour gets the sRGB curve; mattes and the alpha channel stay linear
                f[..., :3] = _srgb(f[..., :3])
        img = (f * 255 + 0.5).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img


def _qimage(bgr8: np.ndarray) -> QImage:
    if bgr8.shape[2] == 4:
        px, fmt = cv2.cvtColor(bgr8, cv2.COLOR_BGRA2RGBA), QImage.Format_RGBA8888
    else:
        px, fmt = np.ascontiguousarray(bgr8), QImage.Format_BGR888
    h, w, c = px.shape
    return QImage(px.data, w, h, c * w, fmt).copy()  # copy: own the pixels


def to_display(img: np.ndarray) -> QImage:
    """A cv2 frame -> RGB (or straight-alpha RGBA) QImage at most MAX_WIDTH wide."""
    return _qimage(_to8(img))


def _merge_alpha(img, matte):
    """A foreground frame plus its matte -> BGRA, when the two line up."""
    if (matte is None or img.ndim != 3 or img.shape[2] != 3 or matte.shape[:2] != img.shape[:2]
            or matte.dtype != img.dtype):
        return img
    return np.dstack([img, matte if matte.ndim == 2 else matte[..., :1]])


def _pack(b: np.ndarray):
    """uint8 BGR(A) proxy -> (JPEG colour, PNG alpha or None): ~100 KB a frame instead of ~2 MB."""
    colour = b if b.shape[2] == 3 else cv2.cvtColor(b, cv2.COLOR_BGRA2BGR)
    jpg = cv2.imencode(".jpg", colour, [cv2.IMWRITE_JPEG_QUALITY, 90])[1]
    alpha = None
    if b.shape[2] == 4 and b[..., 3].min() < 255:
        alpha = cv2.imencode(".png", np.ascontiguousarray(b[..., 3]), [cv2.IMWRITE_PNG_COMPRESSION, 1])[1]
    return jpg, alpha


class _Source:
    """One clip (video file or folder of frames).

    Full-quality frames decode on request (any thread) into a small LRU cache; for long-GOP H.264 that means
    a slow seek. So a background thread also decodes the whole clip once, front to back, into small JPEG
    proxies: scrubbing and playback show those and never seek.
    """

    def __init__(self, path: str, proxies: bool = True):
        p = Path(path)
        self.path, self.name = str(p), p.name
        self.cap, self.files, self.count, self.fps, self.error = None, [], 0, 0.0, ""
        self.size = (0, 0)
        self.pos = -1  # the frame cap.read() returns next without seeking
        self.offset = 0  # timeline frame where this source's first frame sits
        self.cache = OrderedDict()
        if not p.exists():
            self.error = f"Can't find {self.name}."
        elif p.is_dir():
            self.files = sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS)
            self.count = len(self.files)
            if not self.files:
                self.error = f"No image frames found in {self.name}."
        else:
            cap = cv2.VideoCapture(self.path)
            self.count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
            if self.count > 0:
                self.cap, self.fps, self.pos = cap, cap.get(cv2.CAP_PROP_FPS) or 0.0, 0
                self.size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            else:
                cap.release()
                self.error = f"Can't open {self.name} as a video."
        self.alpha = None  # a foreground output borrows its transparency from the matte rendered next to it
        m = re.fullmatch(r"(.+)_fg(\.mov|\.mp4|_exr)", self.name)
        if m and not self.error and (a := p.with_name(f"{m[1]}_alpha{m[2]}")).exists():
            matte = _Source(str(a), proxies=False)
            self.alpha = None if matte.error else matte

        self._io = threading.Lock()  # one full-quality decode at a time (capture / ffmpeg state)
        self._cache_lock = threading.Lock()
        self._closed, self._proc = False, None
        self.proxy: list = [None] * self.count
        self.proxied, self.building = 0, False
        if proxies and not self.error:
            self.building = True
            threading.Thread(target=self._build_proxies, daemon=True).start()

    # --- full quality ---------------------------------------------------------
    def cached(self, i: int) -> QImage | None:
        with self._cache_lock:
            return self.cache.get(i)

    def frame(self, i: int) -> QImage | None:
        """Full-quality frame i; may seek (slow). Safe to call from any thread."""
        i = min(max(i, 0), self.count - 1)
        with self._cache_lock:
            if i in self.cache:
                self.cache.move_to_end(i)
                return self.cache[i]
        with self._io:
            if self._closed:
                return None
            img = self._read(i)
            if img is not None and self.alpha is not None:
                img = _merge_alpha(img, self.alpha._read(min(i, self.alpha.count - 1)))
        if img is None:
            return None
        q = to_display(img)
        with self._cache_lock:
            self.cache[i] = q
            if len(self.cache) > CACHE_SIZE:
                self.cache.popitem(last=False)
        return q

    def _read(self, i: int):
        """Raw cv2 frame i (no caching), or None. Callers hold self._io."""
        if self.cap is not None and self.path.endswith("_cutout.mov"):
            return self._read_bgra(i)
        if self.cap is not None:
            if i != self.pos:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, img = self.cap.read()
            self.pos = i + 1 if ok else -1
            return img if ok else None
        return cv2.imread(str(self.files[i]), cv2.IMREAD_UNCHANGED)

    def _read_bgra(self, i: int):
        # shortcut: one ffmpeg call per full-quality cutout frame (~0.2 s) because cv2 drops ProRes 4444 alpha;
        # scrubbing uses the proxies, so this only runs once the frame stays put.
        w, h = self.size
        t = max(0.0, (i - 0.25) / (self.fps or 24.0))  # a hair early so frame i isn't skipped
        try:
            r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.6f}", "-i", self.path, "-frames:v", "1",
                                "-f", "rawvideo", "-pix_fmt", "bgra", "-"], capture_output=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            return None
        if r.returncode or len(r.stdout) != w * h * 4:
            return None
        return np.frombuffer(r.stdout, np.uint8).reshape(h, w, 4)

    # --- proxies --------------------------------------------------------------
    def proxy_frame(self, i: int) -> QImage | None:
        p = self.proxy[i] if 0 <= i < len(self.proxy) else None
        if p is None:
            return None
        b = cv2.imdecode(p[0], cv2.IMREAD_COLOR)
        if p[1] is not None:
            b = np.dstack([b, cv2.imdecode(p[1], cv2.IMREAD_GRAYSCALE)])
        return _qimage(b)

    def _build_proxies(self):
        # shortcut: proxies live in RAM (~100 KB a frame, ~1 GB per 10k frames); spill to disk if longer clips matter.
        try:
            frames = self._video_proxies() if self.cap is not None else self._folder_proxies()
            for i, b in enumerate(frames):
                if self._closed or i >= self.count:
                    break
                if b is not None:
                    self.proxy[i] = _pack(b)
                self.proxied = i + 1
        except (OSError, ValueError, cv2.error):
            pass  # proxies only speed things up; full-quality decoding still works
        finally:
            self.building = False
            if self._proc is not None:
                self._proc.kill()
                self._proc.wait()
                self._proc.stdout.close()

    def _video_proxies(self):
        """One ffmpeg pass: decode, (merge the matte,) scale, hand back BGRA frames."""
        w0, h0 = self.size
        pw = min(PROXY_WIDTH, w0)
        ph = max(2, round(h0 * pw / w0 / 2) * 2)
        cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", self.path]
        if self.alpha is not None:
            cmd += ["-i", self.alpha.path, "-filter_complex",
                    f"[1:v]format=gray[a];[0:v][a]alphamerge,scale={pw}:{ph}"]
        else:
            cmd += ["-vf", f"scale={pw}:{ph}"]
        cmd += ["-an", "-sn", "-f", "rawvideo", "-pix_fmt", "bgra", "-"]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        n = pw * ph * 4
        while not self._closed:
            buf = self._proc.stdout.read(n)
            if len(buf) < n:
                return
            yield np.frombuffer(buf, np.uint8).reshape(ph, pw, 4)

    def _folder_proxies(self):
        mattes = self.alpha.files if self.alpha is not None else []
        for i, f in enumerate(self.files):
            img = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
            if img is not None and i < len(mattes):
                img = _merge_alpha(img, cv2.imread(str(mattes[i]), cv2.IMREAD_UNCHANGED))
            yield None if img is None else _to8(img, PROXY_WIDTH)

    def close(self):
        self._closed = True
        proc = self._proc
        if proc is not None:
            proc.kill()  # unblocks the proxy thread's read
        with self._io:
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            if self.alpha is not None:
                self.alpha.close()


class _Bridge(QObject):
    sharp_loaded = Signal(int)  # emitted from the loader thread, delivered on the GUI thread


def _label(p: QPainter, text: str, x: int, right: bool = False):
    px = max(14, p.device().width() // 50)  # same on-screen size in every mode
    font = QFont()
    font.setPixelSize(px)
    font.setBold(True)
    p.setFont(font)
    tw = p.fontMetrics().horizontalAdvance(text) + px
    r = QRect(x - tw - px // 2 if right else x + px // 2, px // 2, tw, round(px * 1.6))
    p.fillRect(r, QColor(0, 0, 0, 150))
    p.setPen(Qt.white)
    p.drawText(r, Qt.AlignCenter, text)


def _checker_brush() -> QBrush:
    """White / light grey squares, like image viewers show behind transparent PNGs."""
    tile = QPixmap(32, 32)
    tile.fill(QColor(255, 255, 255))
    p = QPainter(tile)
    for x, y in ((0, 0), (16, 16)):
        p.fillRect(x, y, 16, 16, QColor(204, 204, 204))
    p.end()
    return QBrush(tile)


class _Canvas(QWidget):
    """Paints the composed image fitted to the widget, Ctrl+wheel zooms at the cursor, middle-drag pans;
    left-dragging near the wipe border moves it, or paints while the exclusion brush is on."""

    def __init__(self, viewer: "Viewer"):
        super().__init__(viewer)
        self.viewer, self.target = viewer, QRectF()
        self.zoom, self.pan = 1.0, QPointF()  # pan: image centre offset from the widget centre, in pixels
        self._pan_from, self._wiping = None, False
        self._checker = _checker_brush()
        self.setMouseTracking(True)  # hover cursor over the wipe border
        self.setMinimumSize(320, 180)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setFocusPolicy(Qt.ClickFocus)  # so Left/Right reach the viewer after clicking the image

    def _fitted(self) -> QSizeF:
        img = self.viewer._image
        return QSizeF(img.size().scaled(self.size(), Qt.KeepAspectRatio)) * self.zoom

    def _clamp_pan(self):
        """Keep the zoomed image covering the view (and centred on an axis where it is smaller)."""
        s = self._fitted()
        mx, my = max(0.0, (s.width() - self.width()) / 2), max(0.0, (s.height() - self.height()) / 2)
        self.pan = QPointF(min(max(self.pan.x(), -mx), mx), min(max(self.pan.y(), -my), my))

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(24, 24, 23))
        img, msg = self.viewer._image, self.viewer._message
        text_rect = self.rect().adjusted(16, 16, -16, -16)
        if img.isNull():
            self.target = QRectF()
            p.setPen(QColor(210, 210, 210))
            p.drawText(text_rect, Qt.AlignCenter | Qt.TextWordWrap, msg or HINT)
            return
        self._clamp_pan()
        self.target = QRectF(QPointF(), self._fitted())
        self.target.moveCenter(QRectF(self.rect()).center() + self.pan)
        if img.hasAlphaChannel():
            p.setBrushOrigin(self.target.topLeft().toPoint())
            p.fillRect(self.target, self._checker)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.drawImage(self.target, img)
        split = self.viewer._split_at
        if split is not None:  # thin black border between before and after, same width at any zoom
            x = self.target.left() + split * self.target.width()
            p.setPen(QPen(QColor(0, 0, 0), 2))
            p.drawLine(QPointF(x, max(self.target.top(), 0.0)), QPointF(x, min(self.target.bottom(), self.height())))
        self.viewer.mask_bar.paint(p, self)
        if msg:
            p.setPen(QColor(255, 120, 120))
            p.drawText(text_rect, Qt.AlignBottom | Qt.AlignHCenter | Qt.TextWordWrap, msg)

    def wheelEvent(self, e):
        dy = e.angleDelta().y()
        if not (e.modifiers() & Qt.ControlModifier) or not dy or self.viewer._image.isNull():
            return super().wheelEvent(e)
        old = self.zoom
        self.zoom = min(max(old * 2 ** (dy / 480), 1.0), MAX_ZOOM)
        if self.zoom == 1.0:
            self.pan = QPointF()  # fully zoomed out: back to the default view
        else:  # keep the image point under the cursor where it is
            rel = e.position() - QRectF(self.rect()).center() - self.pan
            self.pan += rel - rel * (self.zoom / old)
        self._clamp_pan()
        self.update()
        e.accept()

    def _near_split(self, x: float) -> bool:
        split = self.viewer._split_at
        if split is None or self.viewer.mode() != "wipe" or self.target.width() <= 0:
            return False
        return abs(x - (self.target.left() + split * self.target.width())) <= SPLIT_GRAB_PX

    def mousePressEvent(self, e):
        if e.button() == Qt.MiddleButton:
            self._pan_from = e.position()
            QGuiApplication.setOverrideCursor(Qt.ClosedHandCursor)
        elif e.button() == Qt.LeftButton and self.viewer.mask_bar.active():
            self.viewer.mask_bar.press(self, e.position())
        elif e.button() == Qt.LeftButton and self._near_split(e.position().x()):
            self._wiping = True

    def mouseMoveEvent(self, e):
        if self._pan_from is not None and e.buttons() & Qt.MiddleButton:
            self.pan += e.position() - self._pan_from
            self._pan_from = e.position()
            self._clamp_pan()
            self.update()
        elif self.viewer.mask_bar.active():
            self.setCursor(Qt.CrossCursor)
            self.viewer.mask_bar.move(self, e.position())
        elif self._wiping and e.buttons() & Qt.LeftButton:
            self._drag(e)
        elif not e.buttons():
            self.setCursor(Qt.SplitHCursor if self._near_split(e.position().x()) else Qt.ArrowCursor)

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.MiddleButton and self._pan_from is not None:
            self._pan_from = None
            QGuiApplication.restoreOverrideCursor()
        elif e.button() == Qt.LeftButton:
            self._wiping = False
            self.viewer.mask_bar.release()

    def leaveEvent(self, e):
        self.viewer.mask_bar.hover(self, None)

    def _drag(self, e):
        if self.viewer.mode() == "wipe" and self.target.width() > 0:
            self.viewer.set_wipe((e.position().x() - self.target.left()) / self.target.width())


class Viewer(QWidget):
    frame_changed = Signal(int)
    debug_toggled = Signal(bool)
    open_requested = Signal()  # the "Open clip…" button shown while nothing is loaded

    def __init__(self, parent=None, state_file: str | Path | None = None):
        super().__init__(parent)
        self._before = self._after = None
        if state_file is None:
            config = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
            state_file = config / "justkey" / "viewer.ini"
        self._state = QSettings(str(state_file), QSettings.IniFormat)
        self._debug_on, self._debug_srcs = False, (None, None)  # debug mode always starts off
        self._debug_paths = {k: str(self._state.value(f"debug/{k}", "") or "") for k in DEBUG_KINDS}
        self._frame, self._mode, self._wipe = 0, "wipe", 0.5
        self._after_offset = 0
        self._image, self._message = QImage(), ""
        self._split_at = None  # before/after border as a fraction of the composed width
        self._shown = [(None, None), (None, None)]  # last (source, image) per side: stand-in while decoding
        self._waiting = False  # a side shows a stand-in (or nothing) until its proxy or full frame arrives
        self._sharp_timer = QTimer(self, singleShot=True, interval=SHARP_DELAY_MS)
        self._sharp_timer.timeout.connect(self._load_sharp)
        self._loader = ThreadPoolExecutor(max_workers=1)
        self._bridge = _Bridge(self)
        self._bridge.sharp_loaded.connect(self._on_sharp_loaded)
        self._poll = QTimer(self, interval=250)  # while proxies build: progress text, fill in stand-ins
        self._poll.timeout.connect(self._on_poll)

        self._outputs = QComboBox()
        self._outputs.setToolTip("Which rendered output to compare against the original clip.")
        self._outputs.setPlaceholderText("No renders found yet")
        self._outputs.setMinimumContentsLength(12)  # a long file name must not widen the window
        self._outputs.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self._outputs.setMaximumWidth(460)
        self._outputs.setEnabled(False)
        self._outputs.currentIndexChanged.connect(
            lambda i: i >= 0 and self.set_after(self._outputs.itemData(i)))
        self._mode_group = QButtonGroup(self)  # exclusive: one view at a time
        for i, (text, tip) in enumerate(zip(MODE_LABELS, MODE_TIPS)):
            self._mode_group.addButton(QToolButton(text=text, toolTip=tip, checkable=True), i)
        self._mode_group.idClicked.connect(lambda i: self.set_mode(MODES[i]))
        self._canvas = _Canvas(self)
        self._empty = self._build_empty_state()
        self.mask_bar = MaskBar(self)

        def button(icon, tip, slot):
            b = QToolButton()
            theme.set_icon(b, icon)
            b.setIconSize(QSize(20, 20))
            b.setToolTip(tip)
            b.setAccessibleName(tip)
            b.clicked.connect(slot)
            return b

        self._play = button("play", "Play / pause", self._toggle_play)
        back = button("step-back", "Previous frame (Left arrow)",
                      lambda: self.set_frame(self._frame - 1))
        fwd = button("step-forward", "Next frame (Right arrow)",
                     lambda: self.set_frame(self._frame + 1))
        self._slider = QSlider(Qt.Horizontal)
        self._slider.setToolTip("Drag to scrub through the clip (Left/Right arrows step one frame).")
        self._slider.valueChanged.connect(self.set_frame)
        self._spin = QSpinBox()
        self._spin.setToolTip("Go to a frame number.")
        for w, name in ((self._outputs, "Compare with"), (self._slider, "Timeline"), (self._spin, "Frame number")):
            w.setAccessibleName(name)
        self._spin.valueChanged.connect(lambda v: self.set_frame(v - 1))
        self._count_label = QLabel()
        self._cache_label = QLabel()
        self._cache_label.setProperty("muted", True)
        self._cache_label.setToolTip("Preparing quick preview frames so scrubbing and playback stay smooth.")
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)

        top = QHBoxLayout()
        top.addWidget(QLabel("Compare with"))
        top.addWidget(self._outputs, 1)
        top.addStretch()
        views = QHBoxLayout()
        views.setSpacing(2)
        for b in self._mode_group.buttons():
            views.addWidget(b)
        top.addLayout(views)
        top.addWidget(self._build_debug_button())
        bottom = QHBoxLayout()
        for w in (back, self._play, fwd):
            bottom.addWidget(w)
        bottom.addWidget(self._slider, 1)
        bottom.addWidget(self._spin)
        bottom.addWidget(self._count_label)
        bottom.addWidget(self._cache_label)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(10)
        lay.addLayout(top)
        lay.addWidget(self.mask_bar)
        lay.addWidget(self._canvas, 1)
        lay.addLayout(bottom)
        self.set_mode("wipe")
        self._sources_changed()

    def _build_empty_state(self) -> QFrame:
        """Covers the canvas until there is something to show."""
        cover, box = QFrame(self._canvas, objectName="emptyState"), QFrame(objectName="dropZone")
        title = QLabel("Open a green-screen clip")
        title.setProperty("heading", True)
        where = QLabel("Drop a video or a folder of image frames anywhere in this window, or choose a file.")
        steps = QLabel("Then adjust the settings on the left, try them on one frame with Quick check, and Render.")
        button = QPushButton("Open clip…", toolTip="Choose a video file to key.")
        theme.set_icon(button, "clip")
        button.setIconSize(QSize(18, 18))
        button.clicked.connect(self.open_requested)
        lay = QVBoxLayout(box)
        lay.setSpacing(12)
        lay.addStretch()
        for w in (title, where, steps):
            w.setAlignment(Qt.AlignCenter)
            w.setWordWrap(True)
            lay.addWidget(w)
        steps.setProperty("muted", True)
        lay.addWidget(button, 0, Qt.AlignCenter)
        lay.addStretch()
        for outer, inner in ((self._canvas, cover), (cover, box)):
            fill = QVBoxLayout(outer)
            fill.setContentsMargins(0, 0, 0, 0)
            fill.addWidget(inner)
        return cover

    # --- debug mode: preview any raw clip against any finished render ------
    def _build_debug_button(self) -> QToolButton:
        self._debug_btn = QToolButton(text="Debug")
        self._debug_btn.setToolTip("Debug mode: preview a raw clip against a render you made earlier, "
                                   "as the viewer would show it after a render finishes.")
        self._debug_menu = QMenu(self)
        box = QWidget()
        grid = QGridLayout(box)
        self._debug_check = QCheckBox("Debug mode")
        self._debug_check.setToolTip("Show the two files below instead of the current clip and its renders.")
        self._debug_check.toggled.connect(self.set_debug)
        grid.addWidget(self._debug_check, 0, 0, 1, 3)
        self._debug_labels = {}
        for row, (kind, title) in enumerate(DEBUG_KINDS.items(), 1):
            grid.addWidget(QLabel(title), row, 0)
            self._debug_labels[kind] = QLabel()
            grid.addWidget(self._debug_labels[kind], row, 1)
            b = QPushButton("File…", toolTip=f"Choose the {title.lower()}.")
            b.clicked.connect(lambda _=False, kind=kind: self._pick_debug(kind))
            grid.addWidget(b, row, 2)
            self._show_debug_path(kind)
        action = QWidgetAction(self._debug_menu)
        action.setDefaultWidget(box)
        self._debug_menu.addAction(action)
        self._debug_btn.clicked.connect(self._show_debug_menu)
        return self._debug_btn

    def _show_debug_menu(self):
        b = self._debug_btn
        self._debug_menu.popup(b.mapToGlobal(b.rect().bottomRight())
                               - QPoint(self._debug_menu.sizeHint().width(), 0))  # right-aligned under it

    def _pick_debug(self, kind: str):
        self._debug_menu.close()  # a file dialog can't take clicks while the menu holds the mouse
        old = self._debug_paths[kind]
        path, _ = QFileDialog.getOpenFileName(self, f"Choose {DEBUG_KINDS[kind].lower()}",
                                              str(Path(old).parent) if old else "",
                                              options.BY_DEST["input"].file_filter)
        if path:
            self.set_debug_path(kind, path)
        self._show_debug_menu()

    def _show_debug_path(self, kind: str):
        path = self._debug_paths[kind]
        self._debug_labels[kind].setText(Path(path).name if path else "none")
        self._debug_labels[kind].setToolTip(path)

    def set_debug_path(self, kind: str, path: str):
        """`kind` is "raw" or "rendered"; the path is remembered between sessions."""
        self._debug_paths[kind] = path
        self._state.setValue(f"debug/{kind}", path)
        self._state.sync()
        self._show_debug_path(kind)
        if self._debug_on:
            self.set_debug(True)

    def set_debug(self, on: bool):
        for s in self._debug_srcs:
            if s:
                s.close()
        self._debug_on = bool(on)
        self._debug_srcs = tuple(_Source(self._debug_paths[k]) if on and self._debug_paths[k] else None
                                 for k in DEBUG_KINDS)
        self._debug_check.blockSignals(True)
        self._debug_check.setChecked(self._debug_on)
        self._debug_check.blockSignals(False)
        self._debug_btn.setText("Debug (on)" if self._debug_on else "Debug")
        self._outputs.setEnabled(not self._debug_on and self._outputs.count() > 0)
        self._sources_changed()
        self.debug_toggled.emit(self._debug_on)

    def debug_enabled(self) -> bool:
        return self._debug_on

    def _pair(self):
        """(before, after) sources on screen: the debug files while debug mode is on."""
        return self._debug_srcs if self._debug_on else (self._before, self._after)

    # --- sources ----------------------------------------------------------
    def set_before(self, path: str | None):
        if path and self._before and not self._before.error and self._before.path == str(Path(path)):
            return  # same clip: keep its decoded frames and proxies
        if self._before:
            self._before.close()
        self._before = _Source(path) if path else None
        self._sources_changed()

    def set_after(self, path: str | None):
        if self._after:
            self._after.close()
        self._after = _Source(path) if path else None
        if self._after:
            self._after.offset = self._after_offset
        self._sources_changed()

    def set_output_dir(self, output_dir: str | None, clip_name: str | None = None, start: int = 0):
        """`start` = source frame the render began at (frame limit with a middle start)."""
        self._after_offset = start
        if clip_name is None and self._before:
            clip_name = _clip_name(self._before.path)
        clip = re.escape(clip_name) if clip_name else ".+"
        pattern = re.compile(rf"{clip}_(fg|alpha|checker|cutout)(_comp_despill\d+)?(_exr|\.mp4|\.mov)")
        found = []
        if output_dir and Path(output_dir).is_dir():
            for f in Path(output_dir).iterdir():
                m = pattern.fullmatch(f.name)
                if m and f.is_dir() == (m[3] == "_exr"):
                    found.append((list(KIND_LABELS).index(m[1]), f.name, m[1], str(f)))
        self._outputs.blockSignals(True)
        self._outputs.clear()
        for _, name, kind, path in sorted(found):
            self._outputs.addItem(f"{KIND_LABELS[kind]}  ({name})", path)
        self._outputs.setCurrentIndex(0 if found else -1)  # a placeholder stops Qt auto-selecting
        self._outputs.blockSignals(False)
        self._outputs.setEnabled(bool(found) and not self._debug_on)
        self.set_after(self._outputs.itemData(0) if found else None)

    def _sources_changed(self):
        self._empty.setVisible(not self._debug_on and not any(self._pair()))
        fps = next((s.fps for s in self._pair() if s and s.fps), 24.0)
        self._timer.setInterval(round(1000 / min(fps, 30)))
        self.set_frame(self._frame)
        self.mask_bar.refresh()

    def clear(self):
        self._timer.stop()
        theme.set_icon(self._play, "play")
        self._outputs.blockSignals(True)
        self._outputs.clear()
        self._outputs.blockSignals(False)
        self._outputs.setEnabled(False)
        for s in (self._before, self._after):
            if s:
                s.close()
        self._before = self._after = None
        self._sources_changed()

    # --- frames -----------------------------------------------------------
    def frame(self) -> int:
        return self._frame

    def frame_count(self) -> int:
        counts = [s.count for s in self._pair() if s and not s.error]
        if self._debug_on:  # two unrelated files: stop at the end of the shorter one
            return min(counts, default=0)
        return max(counts, default=0)

    def set_frame(self, index: int):
        n = self.frame_count()
        index = min(max(int(index), 0), max(n - 1, 0))
        changed, self._frame = index != self._frame, index
        for w in (self._slider, self._spin):
            w.blockSignals(True)
        self._slider.setRange(0, max(n - 1, 0))
        self._slider.setValue(index)
        self._spin.setRange(1, max(n, 1))
        self._spin.setValue(index + 1)
        for w in (self._slider, self._spin):
            w.blockSignals(False)
            w.setEnabled(n > 0)
        self._count_label.setText(f"frame {index + 1} / {n}" if n else "no frames")
        self._render()
        self._update_cache_label()
        if changed:
            self.frame_changed.emit(index)

    def _toggle_play(self):
        if self._timer.isActive():
            self._timer.stop()
        elif self.frame_count() > 1:
            self._timer.start()
        theme.set_icon(self._play, "pause" if self._timer.isActive() else "play")

    def _tick(self):
        n = self.frame_count()
        self.set_frame((self._frame + 1) % n if n else 0)  # loops

    def keyPressEvent(self, e):
        step = {Qt.Key_Left: -1, Qt.Key_Right: 1}.get(e.key())
        if step:
            self.set_frame(self._frame + step)
        else:
            super().keyPressEvent(e)

    # --- display ----------------------------------------------------------
    def set_mode(self, mode: str):
        i = MODES.index(mode)  # ValueError for an unknown mode
        self._mode = mode
        self._mode_group.button(i).setChecked(True)
        self._canvas.unsetCursor()  # the canvas shows the split cursor only near the wipe border
        self._render()

    def mode(self) -> str:
        return self._mode

    def set_wipe(self, fraction: float):
        self._wipe = min(max(float(fraction), 0.0), 1.0)
        if self._mode == "wipe":
            self._render()

    def current_image(self) -> QImage:
        return self._image

    def _render(self, schedule: bool = True):
        """Show the current frame now: full quality if cached, else its proxy (or a stand-in) and, with
        `schedule`, load full quality once the frame has stayed put for SHARP_DELAY_MS."""
        frames, errors = [], []
        sharp_missing, self._waiting = False, False
        if self._debug_on and not any(self._pair()):
            errors.append("Debug mode is on: choose the raw and rendered footage with the Debug button.")
        for side, src in enumerate(self._pair()):
            img = None
            if src and src.error:
                errors.append(src.error)
            elif src and 0 <= self._frame - src.offset < src.count:  # outside a partial render: source alone
                j = self._frame - src.offset
                img = src.cached(j)
                if img is None and (j == 0 or src.cap is None):
                    img = src.frame(j)  # no seek needed (first frame, image folders): decode right away
                    if img is None:
                        errors.append(f"Couldn't read frame {self._frame + 1} of {src.name}.")
                if img is None:
                    img = src.proxy_frame(j)
                if img is None and self._shown[side][0] is src:
                    img, self._waiting = self._shown[side][1], True
                elif img is None:
                    self._waiting = True
                sharp_missing |= src.cached(j) is None
            frames.append(img)
            if img is not None:
                self._shown[side] = (src, img)
        self._message = "  ".join(errors)
        self._image = self._compose(*frames)
        self._canvas.update()
        if sharp_missing and schedule:
            self._sharp_timer.start()  # restarted by every scrub step / playback tick

    def _load_sharp(self):
        frame = self._frame
        todo = [(s, frame - s.offset) for s in self._pair()
                if s and not s.error and 0 <= frame - s.offset < s.count and s.cached(frame - s.offset) is None]
        if todo:
            self._loader.submit(self._decode_sharp, frame, todo)

    def _decode_sharp(self, frame: int, todo):  # loader thread
        for src, j in todo:
            if self._frame != frame:
                return  # moved on; that frame schedules its own load
            src.frame(j)
        self._bridge.sharp_loaded.emit(frame)

    def _on_sharp_loaded(self, frame: int):
        if frame == self._frame:
            self._render(schedule=False)  # no retry loop if a frame can't be decoded

    def _update_cache_label(self):
        building = [s for s in self._pair() if s and s.building and s.count]
        pct = min(s.proxied / s.count for s in building) if building else 1.0
        self._cache_label.setText(f"preparing preview {pct:.0%}" if building else "")
        if building and not self._poll.isActive():
            self._poll.start()
        elif not building:
            self._poll.stop()

    def _on_poll(self):
        if self._waiting:
            self._render(schedule=False)
        self._update_cache_label()

    def release(self):
        """Stop background decoding and close every clip (normal and debug)."""
        self._timer.stop()
        self._sharp_timer.stop()
        self._poll.stop()
        for s in (self._before, self._after, *self._debug_srcs):
            if s:
                s.close()
        self._loader.shutdown(wait=False, cancel_futures=True)

    def _compose(self, b: QImage | None, a: QImage | None) -> QImage:
        self._split_at = None
        if b is None or a is None or self._mode in ("before", "after"):
            # one image: the chosen side, or whichever side exists
            text, img = ("After", a) if (self._mode == "after" and a) or b is None else ("Before", b)
            if img is None:
                return QImage()
            out = img.convertToFormat(FMT)
            p = QPainter(out)
            _label(p, text, 0)
            p.end()
            return out
        w, h = b.width(), b.height()
        if self._mode == "wipe":
            out = b.convertToFormat(FMT)
            x = round(self._wipe * w)
            p = QPainter(out)
            p.setClipRect(x, 0, w - x, h)
            p.setCompositionMode(QPainter.CompositionMode_Source)  # the after side's transparency replaces
            p.drawImage(QRect(0, 0, w, h), a)
            p.setCompositionMode(QPainter.CompositionMode_SourceOver)
            p.setClipping(False)
            self._split_at = self._wipe  # the canvas draws the border line
            _label(p, "Before", 0)
            _label(p, "After", w, right=True)
        else:  # side by side, after scaled to the before height
            aw = round(a.width() * h / a.height())
            out = QImage(w + aw, h, FMT)
            out.fill(Qt.transparent)
            p = QPainter(out)
            p.drawImage(0, 0, b)
            p.drawImage(QRect(w, 0, aw, h), a)
            self._split_at = w / (w + aw)
            _label(p, "Before", 0)
            _label(p, "After", w)
        p.end()
        return out

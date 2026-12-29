"""Exclusion brush: strokes, crop maths, what the engine gets to see, and how a mask travels with its clip."""
import json

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMessageBox

from justkey_gui import exclusion, gpu, options
from justkey_gui.mask_brush import ClipMask

W, H = 2560, 1440
LEFT_HALF = {"size": [W, H], "strokes": [[1200, [[600, -100], [600, 1600], [0, 1600], [0, -100]]]]}  # x <= 1200


def _box(paint):
    raster = np.zeros((H, W), np.uint8)
    paint(raster)
    return exclusion.crop_box(raster)


# --- strokes ------------------------------------------------------------------
def test_undo_redo_reset():
    m = ClipMask(W, H)
    assert not m.can_undo() and not m.can_redo()
    for x in (200, 600, 1000):
        m.begin(x, 500, 100)
        m.end()
    three = m.raster.copy()
    m.undo()
    assert len(m.strokes) == 2 and not m.raster[500, 1000] and m.raster[500, 600] and m.can_redo()
    m.redo()
    assert (m.raster == three).all() and not m.can_redo()
    m.reset()
    assert m.strokes == [] and not m.raster.any()
    m.undo()  # an accidental reset comes back
    assert len(m.strokes) == 3 and (m.raster == three).all()
    m.undo()
    m.begin(1500, 500, 100)  # a new stroke drops the redo steps
    m.end()
    assert not m.can_redo() and len(m.strokes) == 3 and not m.raster[500, 1000]


def test_strokes_have_no_gaps_and_the_right_size():
    m = ClipMask(W, H)
    m.begin(300, 300, 41)
    m.end()  # a single click is a dot
    ys, xs = np.nonzero(m.raster)
    assert abs(np.ptp(xs) + 1 - 41) <= 2 and abs(np.ptp(ys) + 1 - 41) <= 2
    m.begin(100, 900, 20)
    m.extend(2400, 1300)  # one huge mouse jump
    m.extend(2500, -50)  # and off the picture
    m.end()
    t = np.linspace(0, 1, 5000)
    assert m.raster[np.round(900 + 400 * t).astype(int), np.round(100 + 2300 * t).astype(int)].all()
    assert (exclusion.rasterize(m.value()) == m.raster).all()  # the render gets what the screen shows
    assert (exclusion.rasterize(json.loads(json.dumps(m.value()))) == m.raster).all()


# --- crop maths -----------------------------------------------------------------
def test_crop_box():
    assert _box(lambda r: None) == (0, H, 0, W)
    assert _box(lambda r: r.fill(1)) is None
    assert _box(lambda r: r[:, :1280].fill(1)) == (0, H, 1280, W)
    assert _box(lambda r: r[:, :10].fill(1)) == (0, H, 0, W)  # 2550 px still round up to 2560
    assert _box(lambda r: r[500:900, 900:1500].fill(1)) == (0, H, 0, W)  # a hole doesn't shrink the box
    assert _box(lambda r: r[:, 1000:1600].fill(1)) == (0, H, 0, W)

    def one_corner(r):
        r.fill(1)
        r[-1, -1] = 0
    assert _box(one_corner) == (H - 128, H, W - 128, W)


def test_crop_box_always_covers_what_is_left():
    rng = np.random.default_rng(1)
    for _ in range(30):
        y0, y1 = np.sort(rng.integers(0, H + 1, 2))
        x0, x1 = np.sort(rng.integers(0, W + 1, 2))
        if y0 == y1 or x0 == x1:
            continue
        raster = np.ones((H, W), np.uint8)
        raster[y0:y1, x0:x1] = 0
        top, bottom, left, right = exclusion.crop_box(raster)
        assert 0 <= top <= y0 and y1 <= bottom <= H and 0 <= left <= x0 and x1 <= right <= W
        assert (bottom - top) % 128 == 0 or bottom - top == H
        assert (right - left) % 128 == 0
        assert bottom - top < y1 - y0 + 128 and right - left < x1 - x0 + 128


# --- the engine's side ------------------------------------------------------------
@pytest.fixture
def engine(monkeypatch):
    """The engine modules, with everything exclusion.install patches put back afterwards."""
    from corridorkey import runtime, video_io
    for mod, name in ((runtime, "probe_video_meta"), (runtime, "probe_frame_dir_meta"),
                      (runtime, "_crop_native_torch"), (runtime, "apply_auto_vram"), (video_io, "preprocess_video_frame_views"),
                      (video_io, "_read_frame_dir_views"), (video_io, "center_pad_to_shape")):
        monkeypatch.setattr(mod, name, getattr(mod, name))
    return runtime, video_io


def _probe(runtime, path, is_dir=False, scale=1.0):
    if is_dir:
        return runtime.probe_frame_dir_meta(str(path), num_frames=-1, shape_quantum=128, fps=24.0,
                                            exr_linear=False, model_scale=scale)
    return runtime.probe_video_meta(str(path), num_frames=2, shape_quantum=128, native_resolution=True,
                                    start_mode="begin", seed=0, model_scale=scale, linear_brightness=1.0,
                                    linear_contrast=1.0, linear_contrast_pivot=0.18)


def test_engine_only_sees_the_box(engine, sample, tmp_path, monkeypatch):
    import cv2
    import torch
    runtime, video_io = engine
    mask = {"size": [W, H], "strokes": LEFT_HALF["strokes"] + [[200, [[2000, 700]]]]}
    raster = exclusion.rasterize(mask)
    note = exclusion.install(mask)
    assert "keyed only the 1408x1440 area at x=1152, y=0" in note

    meta = _probe(runtime, sample)
    assert meta["shape_hw"] == (1536, 1408) and meta["output_hw"] == (H, W)
    asked = []
    monkeypatch.setattr(runtime, "select_vram_profile", lambda shape, n, gb: asked.append(shape) or (8, 4, False, 9.0))
    monkeypatch.setattr(runtime.torch.cuda, "mem_get_info", lambda: (0, 0))
    runtime.apply_auto_vram(runtime.InferenceConfig(), meta["shape_hw"], 2)
    assert asked == [(1536, 2560)]  # Auto picks the same windows as without a mask
    reader = video_io.SequentialVideoWindowReader(str(sample), meta)
    model, display, _ = reader.window(0, 2)
    reader.close()
    assert model.shape == display.shape == (2, 3, 1536, 1408)
    # the painted dot has become screen green: no edge against the green around it
    dot = display[0, :, 48 + 600:48 + 800, 2000 - 1152 - 100:2000 - 1152 + 100].float()
    assert (dot.amax((1, 2)) - dot.amin((1, 2))).max() < 0.05 and dot[1].mean() > 0.9

    hint = np.zeros((H, W), np.uint8)
    hint[:, 1900:2100] = 255
    cv2.imwrite(str(tmp_path / "hint.png"), hint)
    first = runtime.load_initial_hint_frame(str(tmp_path / "hint.png"), meta)
    every = video_io.preprocess_hint_frame(hint, meta)
    for h in (first, every):
        assert h.shape == (1, 1536, 1408)
        assert h[0, 48 + 100, 1905 - 1152] == 1 and h[0, 48 + 700, 2000 - 1152] == 0  # aligned; painted = no subject

    logits = torch.full((1, 4, 1536, 1408), 0.4)
    logits[:, 0] = 1.0
    checker = torch.from_numpy(runtime.make_checker(H, W))
    meta.update(cutout_linear=False, despill_strength=0.5, linear_contrast=1.3)
    painted = raster > 0
    outputs = {"alpha", "fg", "cutout", "checker"}
    for render in (runtime._render_predictions_torch, runtime._render_predictions_exr_torch):
        out = render(meta, outputs, checker, logits)
        assert all(v.shape[1:3] == (H, W) for v in out.values())
        assert (out["alpha"][0][painted] == 0).all() and (out["alpha"][0][~painted] > 0.99).all()
        assert (out["cutout"][0][painted][:, 3] == 0).all() and (out["cutout"][0][~painted][:, 3] > 0.99).all()
        assert np.abs(out["fg"][0][painted].astype(np.float64)).max() < 1e-6 and (out["fg"][0][~painted] > 0.01).all()
        white, grey = out["checker"][0][0, 0], out["checker"][0][0, 64]  # the checker carries on under the paint
        assert (white > grey).all() and (out["checker"][0][128, 128] == white).all()


def test_engine_with_an_image_folder(engine, sample, tmp_path):
    import cv2
    runtime, video_io = engine
    cap = cv2.VideoCapture(str(sample))
    ok, img = cap.read()
    cap.release()
    cv2.imwrite(str(tmp_path / "f_000000.png"), cv2.resize(img, (640, 360)))
    exclusion.install({"size": [640, 360], "strokes": [[100, [[50, 0], [50, 360]]], [60, [[400, 200]]]]})
    meta = _probe(runtime, tmp_path, is_dir=True)
    assert meta["shape_hw"] == (384, 640) and meta["output_hw"] == (360, 640)  # 540 px round up to 640 anyway
    reader = video_io.SequentialFrameDirWindowReader(str(tmp_path), meta)
    model, display, _ = reader.window(0, 1)
    for view in (model, display):  # filled the same in the linear and the display copy
        area = view[0, :, 12 + 160:12 + 240, 360:440].float()
        assert (area.amax((1, 2)) - area.amin((1, 2))).max() < 0.05


def test_engine_refuses_masks_it_cannot_use(engine, sample):
    runtime, _ = engine
    with pytest.raises(ValueError, match="nothing left to key"):
        exclusion.install({"size": [100, 100], "strokes": [[400, [[50, 50]]]]})
    exclusion.install({"size": [640, 360], "strokes": [[40, [[50, 50]]]]})
    with pytest.raises(ValueError, match="painted on a 640x360 picture"):
        _probe(runtime, sample)


def test_engine_needs_scale_one(engine, sample):
    runtime, _ = engine
    exclusion.install(LEFT_HALF)
    with pytest.raises(ValueError, match="Processing scale"):
        _probe(runtime, sample, scale=0.5)


# --- painting in the viewer ---------------------------------------------------------
@pytest.fixture
def window(qapp, tmp_path, sample):
    from justkey_gui.app import MainWindow
    win = MainWindow(config_dir=tmp_path / "config")
    win.queue.set_autostart(False)
    win.resize(1500, 1000)
    win.show()
    win.settings.set_values({"input": str(sample)})
    qapp.processEvents()
    yield win
    win.queue.shutdown()
    win.close()


def _at(win, x, y, half=0) -> QPoint:
    """Canvas position of source pixel (x, y)."""
    win.viewer._canvas.grab()  # lays out the image
    r = win.viewer.mask_bar._halves(win.viewer._canvas.target)[half]
    return QPointF(r.left() + x / W * r.width(), r.top() + y / H * r.height()).toPoint()


def _drag(win, a, b, half=0):
    c = win.viewer._canvas
    QTest.mousePress(c, Qt.LeftButton, Qt.NoModifier, _at(win, *a, half))
    QTest.mouseMove(c, _at(win, *b, half))
    QTest.mouseRelease(c, Qt.LeftButton, Qt.NoModifier, _at(win, *b, half))


def _painted(win, x, y) -> bool:
    return bool(win.viewer.mask_bar._mask().raster[y, x])


def test_painting_lands_on_the_right_pixels(window, sample):
    v, bar = window.viewer, window.viewer.mask_bar
    _drag(window, (300, 300), (900, 300))
    assert bar.value_for(str(sample)) is None  # brush off: nothing is painted
    bar.toggle.click()
    bar.size_slider.setValue(100)
    v.set_wipe(0.25)
    _drag(window, (600, 300), (900, 300))  # starts right on the wipe line
    assert v._wipe == 0.25 and all(_painted(window, x, 300) for x in range(600, 900, 20))
    assert not _painted(window, 600, 400) and not _painted(window, 1100, 300)

    c = v._canvas  # zoomed and panned
    c.zoom, c.pan = 4.0, QPointF(300, -200)
    c.grab()
    pos = c.rect().center()
    x = round((pos.x() - c.target.left()) / c.target.width() * W)
    y = round((pos.y() - c.target.top()) / c.target.height() * H)
    QTest.mouseClick(c, Qt.LeftButton, Qt.NoModifier, pos)
    assert _painted(window, x, y) and bar._mask().strokes[-1][0] == 100
    (px, py), = bar._mask().strokes[-1][1]
    assert abs(px - x) <= 2 and abs(py - y) <= 2
    c.zoom, c.pan = 1.0, QPointF()

    v.set_after(str(sample))
    v.set_mode("side_by_side")
    for half, y in ((0, 1000), (1, 1200)):  # both halves show the whole frame
        _drag(window, (2000, y), (2300, y), half)
        assert _painted(window, 2150, y) and len(bar._mask().strokes[-1][1]) >= 2
        assert abs(bar._mask().strokes[-1][1][0][0] - 2000) < 15


def test_controls_and_shortcuts(window, qapp):
    v, bar = window.viewer, window.viewer.mask_bar
    assert not any(b.isEnabled() for b in (bar.undo_btn, bar.redo_btn, bar.reset_btn))
    bar.toggle.click()
    _drag(window, (300, 300), (900, 300))
    assert bar.undo_btn.isEnabled() and bar.reset_btn.isEnabled() and not bar.redo_btn.isEnabled()
    assert bar._status.text().endswith("cut out, keying 100%")
    bar.reset_btn.click()
    assert not bar.reset_btn.isEnabled() and bar.undo_btn.isEnabled()
    window.activateWindow()
    v._canvas.setFocus()
    qapp.processEvents()
    QTest.keyClick(v._canvas, Qt.Key_Z, Qt.ControlModifier)
    assert _painted(window, 600, 300)
    QTest.keyClick(v._canvas, Qt.Key_Z, Qt.ControlModifier | Qt.ShiftModifier)
    assert not _painted(window, 600, 300)
    size = bar.size_slider.value()
    QTest.keyClick(v._canvas, Qt.Key_BracketRight)
    assert bar.size_slider.value() > size
    QTest.keyClick(v._canvas, Qt.Key_BracketLeft)
    QTest.keyClick(v._canvas, Qt.Key_BracketLeft)
    assert bar.size_slider.value() < size


def test_overlay_shows_on_every_frame(window):
    v, bar = window.viewer, window.viewer.mask_bar
    v.set_mode("before")
    bar.toggle.click()

    def colour():
        pos = _at(window, 600, 300)
        return v._canvas.grab().toImage().pixelColor(pos)
    plain = colour()
    _drag(window, (300, 300), (900, 300))
    for frame in (0, 5):
        v.set_frame(frame)
        assert colour().red() > plain.red() + 60, frame
    bar.toggle.click()  # still there with the brush put away
    assert colour().red() > plain.red() + 60


# --- the mask travels with its clip -----------------------------------------------------
def test_jobs_keep_the_mask_they_were_queued_with(window, sample, tmp_path, monkeypatch):
    win, bar = window, window.viewer.mask_bar
    win.settings.set_values({"output_dir": str(tmp_path / "out")})
    assert win.queue_current().values["exclusion"] is None
    bar.toggle.click()
    _drag(win, (300, 300), (900, 300))
    job = win.queue_current()
    snapshot = json.dumps(job.values["exclusion"])
    _drag(win, (300, 900), (900, 900))
    assert json.dumps(job.values["exclusion"]) == snapshot != json.dumps(bar.value_for(str(sample)))
    win.queue.cancel(job.id)
    assert json.dumps(win.queue.retry(job.id).values["exclusion"]) == snapshot

    other = tmp_path / "other.mov"
    other.symlink_to(sample)
    win.settings.set_values({"input": str(other)})  # another clip starts clean ...
    assert win.queue_current().values["exclusion"] is None
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    added = []
    monkeypatch.setattr(win.queue, "add", lambda v, name=None: added.append(v))
    win.queue_many([str(sample), str(other)])
    assert added[0]["exclusion"] == bar.value_for(str(sample)) and added[1]["exclusion"] is None
    win.settings.set_values({"input": str(sample)})  # ... and the first one still has its strokes
    assert len(bar._mask().strokes) == 2 and bar.undo_btn.isEnabled()
    assert len(win._render_values()["exclusion"]["strokes"]) == 2


def test_everything_painted_is_refused(window, monkeypatch):
    seen = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: seen.append(a[2]))
    bar = window.viewer.mask_bar
    bar.toggle.click()
    mask = bar._mask()
    mask.begin(W / 2, H / 2, 3200)
    mask.end()
    assert window.queue_current() is None and seen == [exclusion.ALL_PAINTED]


def test_memory_warning_uses_the_crop():
    clip = gpu.ClipInfo(W, H, 500, 60.0)
    card = gpu.GpuInfo(0, "Card", 12288, 11000)
    v = dict(options.defaults(), memory_mode="manual", hann_chunk=8, hann_stride=4, low_vram=False)
    big = dict(v, hann_chunk=24, hann_stride=12)
    assert any("2560x1536" in w for w in gpu.fit_warnings(big, clip, card))
    assert any("1408x1536" in w for w in gpu.fit_warnings(dict(big, hann_chunk=48, exclusion=LEFT_HALF), clip, card))
    assert gpu.fit_warnings(dict(v, exclusion=LEFT_HALF), clip, card) == []

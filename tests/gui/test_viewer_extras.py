"""Viewer zoom / pan, checkerboard behind transparency, fg + alpha pairing, debug mode; checkbox labels."""
import cv2
import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent, QWheelEvent
from PySide6.QtWidgets import QApplication

from justkey_gui import options
from justkey_gui.viewer import Viewer, _Source


@pytest.fixture
def viewer(qapp, tmp_path):
    v = Viewer(state_file=tmp_path / "viewer.ini")
    v.resize(900, 600)
    v.show()
    QApplication.processEvents()
    yield v
    v.set_debug(False)
    v.clear()
    v.close()
    v.deleteLater()


def _wheel(w, pos, dy, mods=Qt.ControlModifier):
    QApplication.sendEvent(w, QWheelEvent(QPointF(pos), QPointF(w.mapToGlobal(pos)), QPoint(), QPoint(0, dy),
                                          Qt.NoButton, mods, Qt.NoScrollPhase, False))


def _mouse(w, kind, pos, button, buttons):
    QApplication.sendEvent(w, QMouseEvent(kind, QPointF(pos), QPointF(w.mapToGlobal(pos)), button, buttons,
                                          Qt.NoModifier))


def _image_point(canvas, pos):
    canvas.grab()  # paints, which updates canvas.target
    t = canvas.target
    return (pos.x() - t.left()) / t.width(), (pos.y() - t.top()) / t.height()


def _frames(sample, n, size=(320, 180)):
    cap = cv2.VideoCapture(str(sample))
    out = [cv2.resize(cap.read()[1], size) for _ in range(n)]
    cap.release()
    return out


def _wait_proxies(viewer, timeout=60):
    import time
    deadline = time.time() + timeout
    while any(s and s.building for s in viewer._pair()) and time.time() < deadline:
        time.sleep(0.05)


def _write(path, frames):
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()


def test_ctrl_wheel_zooms_at_cursor_and_resets_at_full_zoom_out(viewer, sample):
    viewer.set_before(str(sample))
    c = viewer._canvas
    pos = QPoint(c.width() // 3, c.height() // 3)
    spot = _image_point(c, pos)
    _wheel(c, pos, 120, Qt.NoModifier)
    assert c.zoom == 1.0  # plain wheel doesn't zoom
    for _ in range(3):
        _wheel(c, pos, 120)
    assert c.zoom > 1.5
    assert np.allclose(_image_point(c, pos), spot, atol=0.005)  # the point under the cursor stays put
    for _ in range(20):
        _wheel(c, pos, -120)
    assert c.zoom == 1.0 and c.pan == QPointF()


def test_middle_drag_pans_only_when_zoomed(viewer, sample):
    viewer.set_before(str(sample))
    c = viewer._canvas
    mid = c.rect().center()

    def drag(dx, dy):
        _mouse(c, QEvent.MouseButtonPress, mid, Qt.MiddleButton, Qt.MiddleButton)
        _mouse(c, QEvent.MouseMove, mid + QPoint(dx, dy), Qt.NoButton, Qt.MiddleButton)
        _mouse(c, QEvent.MouseButtonRelease, mid + QPoint(dx, dy), Qt.MiddleButton, Qt.NoButton)
        c.grab()

    drag(-60, -40)
    assert c.pan == QPointF()  # nothing to pan at the fitted view
    for _ in range(4):
        _wheel(c, mid, 120)
    start = QPointF(c.pan)
    drag(-60, -40)
    assert c.pan == start + QPointF(-60, -40)
    assert QApplication.overrideCursor() is None


def test_fg_borrows_matte_and_canvas_shows_checker(viewer, sample, tmp_path):
    matte = np.zeros((180, 320, 3), np.uint8)
    matte[:, :160] = 255  # left half solid, right half transparent
    _write(tmp_path / "Clip_fg.mp4", _frames(sample, 3))
    _write(tmp_path / "Clip_alpha.mp4", [matte] * 3)
    src = _Source(str(tmp_path / "Clip_fg.mp4"))
    img = src.frame(0)
    assert src.alpha is not None and img.hasAlphaChannel()
    assert img.pixelColor(40, 90).alpha() > 235 and img.pixelColor(280, 90).alpha() < 10  # mp4v rounding
    src.close()

    viewer.set_after(str(tmp_path / "Clip_fg.mp4"))
    viewer.set_mode("after")
    c = viewer._canvas
    shot = c.grab().toImage()
    t = c.target
    x0, y = int(t.left() + t.width() * 0.8), int(t.center().y())
    reds = [shot.pixelColor(x, y).red() for x in range(x0, x0 + 32)]  # one full period of the 16 px squares
    assert all(min(abs(r - 255), abs(r - 204)) <= 4 for r in reds), reds  # white / light grey squares
    assert max(reds) - min(reds) > 40  # both colours, not a flat fill


def test_debug_mode_previews_picked_files_and_remembers_them(viewer, sample, tmp_path, monkeypatch):
    short = tmp_path / "Short_fg.mp4"
    _write(short, _frames(sample, 5))
    viewer.set_before(str(sample))
    n = viewer.frame_count()
    assert n > 5 and not viewer.debug_enabled()

    viewer._debug_check.setChecked(True)  # the checkbox in the popup
    assert viewer.debug_enabled() and viewer._debug_btn.text() == "Debug (on)"
    assert viewer.frame_count() == 0 and "Debug mode is on" in viewer._message

    monkeypatch.setattr("justkey_gui.viewer.QFileDialog.getOpenFileName", lambda *a, **k: (str(sample), ""))
    viewer._pick_debug("raw")  # the "File…" button
    viewer._debug_menu.close()
    viewer.set_debug_path("rendered", str(short))
    assert viewer.frame_count() == 5  # cut to the shorter file
    viewer.set_frame(10)
    assert viewer.frame() == 4 and viewer._message == "" and not viewer.current_image().isNull()
    assert viewer._pair()[1].name == "Short_fg.mp4"

    viewer.set_debug(False)
    assert viewer.frame_count() == n and viewer._pair()[0].path == str(sample)

    again = Viewer(state_file=tmp_path / "viewer.ini")  # next start: off, paths remembered
    try:
        assert not again.debug_enabled() and not again._debug_check.isChecked()
        assert again._debug_paths == {"raw": str(sample), "rendered": str(short)}
        assert again._debug_labels["rendered"].text() == "Short_fg.mp4"
    finally:
        again.deleteLater()


def test_wipe_border_drags_only_from_close_by_and_draws_a_thin_black_line(viewer, sample):
    viewer.set_before(str(sample))
    viewer.set_after(str(sample))
    viewer.set_wipe(0.5)
    c = viewer._canvas
    shot = c.grab().toImage()
    t = c.target
    y = int(t.center().y())
    border = t.left() + 0.5 * t.width()
    assert shot.pixelColor(int(border), y).getRgb()[:3] == (0, 0, 0)  # black line on the border
    assert shot.pixelColor(int(border) + 6, y).getRgb()[:3] != (0, 0, 0)  # and thin

    def drag(x0, x1):
        _mouse(c, QEvent.MouseButtonPress, QPoint(int(x0), y), Qt.LeftButton, Qt.LeftButton)
        _mouse(c, QEvent.MouseMove, QPoint(int(x1), y), Qt.NoButton, Qt.LeftButton)
        _mouse(c, QEvent.MouseButtonRelease, QPoint(int(x1), y), Qt.LeftButton, Qt.NoButton)

    drag(t.left() + 0.1 * t.width(), t.left() + 0.2 * t.width())  # far from the border: nothing
    assert viewer._wipe == 0.5
    _mouse(c, QEvent.MouseMove, QPoint(int(border) + 7, y), Qt.NoButton, Qt.NoButton)
    assert c.cursor().shape() == Qt.SplitHCursor  # hovering close by shows it can be dragged
    drag(border + 7, t.left() + 0.25 * t.width())  # grabbed a few pixels off: still drags
    assert abs(viewer._wipe - 0.25) < 0.01
    _mouse(c, QEvent.MouseMove, QPoint(int(t.left() + 0.9 * t.width()), y), Qt.NoButton, Qt.NoButton)
    assert c.cursor().shape() == Qt.ArrowCursor


def test_side_by_side_has_a_border_too(viewer, sample):
    viewer.set_before(str(sample))
    viewer.set_after(str(sample))
    viewer.set_mode("side_by_side")
    assert viewer._split_at == 0.5


def test_scrubbing_uses_proxies_then_loads_full_quality(viewer, sample):
    import time
    viewer.set_before(str(sample))
    src = viewer._before
    deadline = time.time() + 60
    while src.building and time.time() < deadline:
        time.sleep(0.05)
    assert not src.building and all(p is not None for p in src.proxy)
    viewer.set_frame(300)
    assert src.cached(300) is None and viewer.current_image().width() == 960  # proxy shown at once
    assert viewer._sharp_timer.isActive()
    deadline = time.time() + 30
    while src.cached(300) is None and time.time() < deadline:
        QApplication.processEvents()
        time.sleep(0.01)
    QApplication.processEvents()
    assert viewer.current_image().width() == 1920  # full quality swapped in once the frame stayed put


def test_render_outside_a_partial_render_shows_the_clip_alone(viewer, sample, tmp_path):
    _write(tmp_path / "Short_fg.mp4", _frames(sample, 3))
    viewer.set_before(str(sample))
    viewer._after_offset = 10
    viewer.set_after(str(tmp_path / "Short_fg.mp4"))
    _wait_proxies(viewer)
    viewer.set_frame(11)
    assert viewer._split_at == 0.5  # inside the render: compared
    viewer.set_frame(40)
    assert viewer._split_at is None and not viewer.current_image().isNull()  # outside: before only


def test_checkbox_text_sits_right_of_the_box(qapp, tmp_path):
    from justkey_gui.settings_panel import SettingsPanel
    panel = SettingsPanel(presets_dir=tmp_path)
    bools = [o for o in options.OPTIONS if o.kind in ("bool", "fixed")]
    assert any(o.dest == "cutout_linear" for o in bools)
    for o in bools:
        assert panel.control(o.dest).text() == o.label and panel._labels[o.dest].text() == ""
    panel.deleteLater()

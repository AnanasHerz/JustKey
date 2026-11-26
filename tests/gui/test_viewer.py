from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest

from justkey_gui.viewer import MODES, Viewer, to_display

TIMING = Path(__file__).resolve().parents[2] / "gui_test_output" / "timing"


@pytest.fixture
def viewer(qapp, tmp_path):
    v = Viewer(state_file=tmp_path / "viewer.ini")
    v.resize(900, 600)
    yield v
    v.clear()
    v.deleteLater()


def _count(path) -> int:
    import cv2
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def test_empty_state(viewer):
    assert viewer.frame_count() == 0 and viewer.frame() == 0
    assert viewer.current_image().isNull()
    viewer.set_frame(10)
    assert viewer.frame() == 0
    viewer.grab()  # paints the hint without raising


def test_before_sample(viewer, sample):
    viewer.set_before(str(sample))
    n = _count(sample)
    assert viewer.frame_count() == n == 526
    img = viewer.current_image()
    assert not img.isNull() and img.width() <= 1920
    assert abs(img.width() / img.height() - 2560 / 1440) < 0.01

    seen = []
    viewer.frame_changed.connect(seen.append)
    viewer.set_frame(10_000)
    assert viewer.frame() == n - 1 and seen == [n - 1]
    viewer.set_frame(-5)
    assert viewer.frame() == 0
    QTest.keyClick(viewer, Qt.Key_Right)
    QTest.keyClick(viewer, Qt.Key_Right)
    QTest.keyClick(viewer, Qt.Key_Left)
    assert viewer.frame() == 1
    assert viewer._count_label.text() == f"frame 2 / {n}" and viewer._spin.value() == 2

    viewer._toggle_play()
    assert viewer._timer.isActive() and viewer._timer.interval() == round(1000 / 30)
    viewer._tick()
    assert viewer.frame() == 2
    viewer._toggle_play()
    assert not viewer._timer.isActive()


def test_modes_and_wipe(viewer, sample):
    viewer.set_before(str(sample))
    viewer.set_after(str(sample))
    for m in MODES:
        viewer.set_mode(m)
        assert viewer.mode() == m and not viewer.current_image().isNull()
    viewer.set_mode("side_by_side")
    single = viewer._before.frame(0)
    assert viewer.current_image().width() == 2 * single.width()

    viewer.set_mode("wipe")
    viewer.set_wipe(0.2)
    assert viewer._split_at == 0.2
    a = viewer._canvas.grab().toImage()
    viewer.set_wipe(0.8)
    assert viewer._split_at == 0.8 and viewer._canvas.grab().toImage() != a  # the border line moved
    viewer.set_wipe(5)
    assert viewer._wipe == 1.0
    viewer.set_mode("before")
    assert viewer._split_at is None  # no border with one clip
    viewer.set_mode("wipe")
    with pytest.raises(ValueError):
        viewer.set_mode("bogus")


def test_output_dir(viewer, sample):
    if not ((TIMING / "Sample_alpha.mp4").exists() and (TIMING / "Sample_fg.mp4").exists()):
        pytest.skip("no previous render in gui_test_output/timing")
    viewer.set_before(str(sample))
    viewer.set_output_dir(str(TIMING))  # clip name taken from the before clip
    names = [Path(viewer._outputs.itemData(i)).name for i in range(viewer._outputs.count())]
    assert names[:2] == ["Sample_fg.mp4", "Sample_alpha.mp4"] and "Sample_settings.txt" not in names
    assert viewer._after.name == "Sample_fg.mp4" and viewer._outputs.currentIndex() == 0
    assert viewer.frame_count() == 526  # the longer of the two
    viewer.set_mode("after")
    viewer.set_frame(300)  # past the end of the 48-frame render: clamps to its last frame
    assert viewer.frame() == 300 and not viewer.current_image().isNull() and viewer._message == ""
    viewer._outputs.setCurrentIndex(1)
    assert viewer._after.name == "Sample_alpha.mp4" and not viewer.current_image().isNull()

    viewer.set_output_dir(str(TIMING), "OtherClip")
    assert viewer._outputs.count() == 0 and viewer._after is None


def test_missing_and_empty(viewer, out_dir):
    viewer.set_before(str(out_dir / "nope.mov"))
    assert viewer.frame_count() == 0 and viewer.current_image().isNull()
    assert "nope.mov" in viewer._message
    viewer.grab()
    viewer.set_after(str(out_dir))  # empty folder
    assert "No image frames" in viewer._message
    viewer.set_output_dir(str(out_dir / "missing_dir"), "Sample")
    assert viewer._outputs.count() == 0


def test_image_folder(viewer, sample, out_dir):
    import cv2
    cap = cv2.VideoCapture(str(sample))
    for i in range(3):
        ok, img = cap.read()
        assert ok
        small = cv2.resize(img, (640, 360))
        cv2.imwrite(str(out_dir / f"f_{i:06d}.png"), small)
    cap.release()
    exr_dir = out_dir / "exr"
    exr_dir.mkdir(exist_ok=True)
    assert cv2.imwrite(str(exr_dir / "f_000000.exr"), small.astype(np.float32) / 255)

    viewer.set_before(str(out_dir))
    viewer.set_after(str(exr_dir))
    assert viewer.frame_count() == 3 and viewer._message == ""
    viewer.set_frame(2)  # after has one frame: clamps to it
    assert viewer.current_image().size().toTuple() == (640, 360)


def test_to_display_formats():
    grey = to_display(np.full((10, 20), 0.5, np.float32))  # 1-channel matte stays linear
    assert grey.pixelColor(0, 0).red() == 128 and grey.width() == 20
    rgb = to_display(np.dstack([np.zeros((4, 4)), np.zeros((4, 4)), np.full((4, 4), 0.5)]).astype(np.float32))
    c = rgb.pixelColor(0, 0)  # BGR red channel, linear 0.5 -> sRGB ~188
    assert (c.red(), c.green(), c.blue()) == (188, 0, 0)
    rgba = np.zeros((32, 32, 4), np.uint8)  # alpha kept, premultiplied; the canvas paints the checkerboard
    rgba[:, :16] = (0, 0, 255, 128)  # half-transparent red (BGRA)
    img = to_display(rgba)
    assert img.hasAlphaChannel() and img.pixelColor(20, 0).alpha() == 0
    c = img.pixelColor(0, 0)
    assert (c.red(), c.green(), c.blue(), c.alpha()) == (255, 0, 0, 128)
    big = to_display(np.zeros((1440, 2560, 3), np.uint8))
    assert big.width() == 1920 and big.height() == 1080


def test_clear(viewer, sample):
    viewer.set_before(str(sample))
    viewer.set_after(str(sample))
    viewer.set_frame(5)
    viewer.clear()
    assert viewer.frame_count() == 0 and viewer.frame() == 0
    assert viewer.current_image().isNull() and viewer._message == ""
    assert viewer._outputs.count() == 0 and not viewer._timer.isActive()

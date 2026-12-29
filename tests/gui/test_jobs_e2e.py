"""End-to-end: real worker + real infer.py on Sample.mov (slow, needs the GPU).

JUSTKEY_E2E_NUM_FRAMES=16 limits the frame count for quick dev runs; without it the
renders use pure defaults. JUSTKEY_E2E_TIMEOUT (s, default 3600) bounds the full render.
"""
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

from justkey_gui import options
from justkey_gui.jobs import TEMP_SUFFIXES, JobQueue, JobState

TEST_OUT = options.REPO_ROOT / "gui_test_output"

pytestmark = pytest.mark.gpu


def _gpu_ready() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available() and (options.REPO_ROOT / "weights" / "corridorkey_v2.safetensors").exists()


if not _gpu_ready():
    pytest.skip("needs a CUDA GPU and weights/corridorkey_v2.safetensors", allow_module_level=True)

NUM_FRAMES = os.environ.get("JUSTKEY_E2E_NUM_FRAMES")
TIMEOUT = float(os.environ.get("JUSTKEY_E2E_TIMEOUT", "3600"))


def _codec(path):
    return subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                           "stream=codec_name,profile", "-of", "csv=p=0", str(path)],
                          capture_output=True, text=True).stdout.strip()


def _values(sample, name):
    out = TEST_OUT / name
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    v = options.defaults()
    v.update(input=str(sample), output_dir=str(out))
    if NUM_FRAMES:
        v["num_frames"] = int(NUM_FRAMES)
    return v


def test_default_render(qapp, sample):
    import cv2
    q = JobQueue()
    job = q.add(_values(sample, "e2e_default"))
    try:
        assert q.wait_idle(TIMEOUT), f"render still running after {TIMEOUT} s"
    finally:
        q.shutdown()
    assert job.state == JobState.DONE, f"{job.error}\n{job.error_detail}"
    expected = int(NUM_FRAMES) if NUM_FRAMES else 526
    assert job.total_frames == expected and job.done_frames == expected
    out = Path(job.values["output_dir"])
    for name in ("Sample_cutout.mov",):  # JustKey's default: one ProRes 4444 file with alpha
        path = out / name
        assert str(path) in job.outputs and _codec(path) == "prores,4444"
        assert path.stat().st_size > 1000  # a 16-frame alpha encodes to only ~10 KB
        cap = cv2.VideoCapture(str(path))
        ok, frame = cap.read()
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        assert ok and frame is not None and frames == expected, (name, frames)


def test_cancel_render(qapp, sample):
    q = JobQueue()
    job = q.add(_values(sample, "e2e_cancel"))
    deadline = time.monotonic() + 900
    while job.state == JobState.RUNNING and job.done_frames == 0 and job.stage != "keying":
        assert time.monotonic() < deadline, "no progress within 900 s"
        qapp.processEvents()
        time.sleep(0.05)
    assert job.state == JobState.RUNNING, f"{job.state}: {job.error}"
    pgid = job.pid
    assert pgid
    q.cancel(job.id)
    assert q.wait_idle(q.kill_grace_s + 30)
    assert job.state == JobState.CANCELLED
    with pytest.raises(ProcessLookupError):
        os.killpg(pgid, 0)
    groups = subprocess.run(["ps", "-eo", "pgid=,comm="], capture_output=True, text=True).stdout
    survivors = [line for line in groups.splitlines() if line.split()[0] == str(pgid)]
    assert survivors == []
    temp_dir = Path(options.BY_DEST["temp_dir"].default)
    assert [s for s in TEMP_SUFFIXES if (temp_dir / f"Sample{s}").exists()] == []


def test_quick_check_renders_the_frame_on_screen(qapp, sample, tmp_path):
    import cv2
    from justkey_gui.app import MainWindow
    win = MainWindow(config_dir=tmp_path)
    try:
        win.settings.set_values({"input": str(sample)})
        win.viewer.set_frame(120)
        job = win.quick_check()
        assert win.queue.wait_idle(600), "quick check still running after 10 minutes"
        assert job.state == JobState.DONE, f"{job.error}\n{job.error_detail}"
        out = Path(job.values["output_dir"])
        for name in ("Sample_cutout.mov",):
            cap = cv2.VideoCapture(str(out / name))
            assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 1, name
            cap.release()
        win.show_job(job)
        assert win.viewer._after.offset == 120 and win.viewer.frame() == 120
    finally:
        win.close()


@pytest.mark.parametrize("output_format", ["video", "exr"])
def test_painted_area_is_cut_out(qapp, sample, tmp_path, output_format):
    """Paint the left half and a dot, render the frame on screen: full-size outputs, alpha exactly 0 there."""
    import cv2
    import numpy as np
    from justkey_gui import exclusion
    from justkey_gui.app import MainWindow
    win = MainWindow(config_dir=tmp_path)
    try:
        win.settings.set_values({"input": str(sample), "output_format": output_format,
                                 "outputs": ["alpha", "fg", "checker", "cutout"]})
        win.viewer.set_frame(30)  # the skeleton is in the right half
        bar = win.viewer.mask_bar
        bar.toggle.click()
        for size, points in ((1200, [(600, -100), (600, 1600), (0, 1600), (0, -100)]), (150, [(2400, 300)])):
            bar._mask().begin(*points[0], size)
            for p in points[1:]:
                bar._mask().extend(*p)
            bar._mask().end()
        painted = exclusion.rasterize(bar.value_for(str(sample))) > 0
        job = win.quick_check()
        assert win.queue.wait_idle(600), "render still running after 10 minutes"
        assert job.state == JobState.DONE, f"{job.error}\n{job.error_detail}"
        out = Path(job.values["output_dir"])
        assert "keyed only the 1408x1440 area" in (out / "Sample_settings.txt").read_text()
        assert any("baton_grid=88x96" in line for line in job.log)  # 1408x1536 / 16
        if output_format == "exr":
            def read(kind):
                folder, = out.glob(f"Sample_{kind}*_exr")
                return cv2.imread(str(next(folder.iterdir())), cv2.IMREAD_UNCHANGED)
            alpha, cutout, fg = read("alpha"), read("cutout"), read("fg")
            assert fg.shape == (1440, 2560, 3) and (fg[painted] == 0).all()
            assert alpha.shape == (1440, 2560) and (alpha[painted] == 0).all()
        else:
            raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(out / "Sample_cutout.mov"), "-f", "rawvideo",
                                  "-pix_fmt", "rgba64le", "-"], capture_output=True).stdout
            cutout = np.frombuffer(raw, np.uint16).reshape(1440, 2560, 4) / 65535
        assert cutout.shape == (1440, 2560, 4) and (cutout[painted][:, 3] == 0).all()
        assert 10_000 < (cutout[..., 3] > 0.9).sum() < 400_000  # the skeleton is still there
    finally:
        win.close()

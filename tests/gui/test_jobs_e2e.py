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

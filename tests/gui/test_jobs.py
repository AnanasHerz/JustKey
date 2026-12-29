"""Fast queue/worker tests: a fake infer script (JUSTKEY_INFER_SCRIPT), no GPU, no video I/O."""
import os
import textwrap
import time

import pytest

from justkey_gui import options
from justkey_gui.jobs import TEMP_SUFFIXES, JobQueue, JobState

# Mode is picked by --seed so one fake script can drive several queued jobs.
FAKE = textwrap.dedent('''
    import os, queue, signal, sys, time
    import numpy as np
    from corridorkey.video_io import ThreadedVideoWriter

    argv = sys.argv[1:]
    def arg(flag, default=None):
        return argv[argv.index(flag) + 1] if flag in argv else default
    mode = int(arg("--seed", 0))

    print("Loading CorridorKey v2 runtime weights: weights/fake.safetensors")
    print("alloc_conf=" + os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""))
    if mode == 1:
        class OutOfMemoryError(RuntimeError):
            pass
        raise OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
    if mode == 2:
        raise RuntimeError("CorridorKey v2 runtime requires a CUDA GPU.")
    if mode == 3:
        sys.stdout.flush()
        os._exit(3)
    if mode in (4, 5):
        if mode == 5:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            print("    Hann stage1: chunk=8, stride=4, windows=100, baton_grid=4x4", flush=True)
            time.sleep(120)
        finally:
            open(os.path.join(arg("--output_dir"), "finally_ran"), "w").close()

    print("  probed 8 frames @ 64x32 (native 64x32, fps 60.00, start=0, pad=(0, 0))")
    print("  Auto VRAM: 11.0 GB available at 64x32 -> hann_chunk=4, hann_stride=2, low_vram=False (estimated peak 1.0 GB)")
    print("  [WARNING] fake warning for the test")
    print("    RVM continuous prepass: T=8, chunk=4")
    print("    Hann stage1: chunk=4, stride=2, windows=3, baton_grid=4x2")
    writers = []
    for _ in range(2):  # alpha + fg: each frame must count once
        w = object.__new__(ThreadedVideoWriter)
        w.err, w.channels, w.q = None, 3, queue.Queue()
        writers.append(w)
    for i, n in enumerate((4, 2, 2)):
        for w in writers:
            w.write_many(np.zeros((n, 2, 2, 3), np.uint16))
        print(f"      window {i + 1}/3 [{i * 2}:{i * 2 + 4}]")
    open(os.path.join(arg("--output_dir"), "Sample_settings.txt"), "w").close()
    print("  wrote 2 output video(s) for Sample (8 frames @ 64x32)")
''')


@pytest.fixture
def fake(tmp_path, monkeypatch):
    script = tmp_path / "fake_infer.py"
    script.write_text(FAKE)
    monkeypatch.setenv("JUSTKEY_INFER_SCRIPT", str(script))
    return script


@pytest.fixture
def make_values(tmp_path, sample):
    def make(mode=0):
        v = options.defaults()
        v.update(input=str(sample), output_dir=str(tmp_path / "out"),
                 temp_dir=str(tmp_path / "cache"), seed=mode)
        os.makedirs(v["output_dir"], exist_ok=True)
        return v
    return make


def wait_for(qapp, cond, timeout=30):
    deadline = time.monotonic() + timeout
    while not cond() and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    return cond()


def group_gone(pid):
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        return True
    return False


def test_progress_stages_and_done(qapp, fake, make_values, tmp_path):
    q = JobQueue()
    job = q.add(make_values())
    assert job.name == "Sample.mov"
    assert q.wait_idle(60)
    assert job.state == JobState.DONE, job.error_detail
    assert job.done_frames == job.total_frames == 8
    assert job.fraction == 1.0
    assert job.warnings == ["fake warning for the test"]
    assert job.outputs == [str(tmp_path / "out" / "Sample_settings.txt")]
    assert job.stage == "finishing"
    assert any("Hann stage1" in line for line in job.log)


@pytest.mark.parametrize("own,expected", [(None, "expandable_segments:True"), ("backend:native", "backend:native")])
def test_worker_avoids_gpu_memory_fragmentation(qapp, fake, make_values, monkeypatch, own, expected):
    """Auto's 24-frame Low-VRAM window at 2304x1440 ran out of memory on a 12 GB card without this setting."""
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    if own:
        monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", own)  # the user's own setting wins
    q = JobQueue()
    job = q.add(make_values())
    assert q.wait_idle(60)
    assert f"alloc_conf={expected}" in job.log


@pytest.mark.parametrize("manual", [False, True])
def test_oom_advice_fits_the_memory_mode(qapp, fake, make_values, manual):
    q = JobQueue()
    job = q.add({**make_values(1), "memory_mode": "manual" if manual else "auto"})
    assert q.wait_idle(60)
    assert job.error_kind == "oom"
    assert ("Memory mode to Auto" in job.error) == manual


def test_reporter_parses_infer_prints():
    import io
    import json
    from justkey_gui.worker import LineTap, Reporter
    buf = io.StringIO()
    rep = Reporter(buf, low_vram=False)
    rep.counting = True
    tap = LineTap(rep)
    tap.write("Loading CorridorKey v2 runtime weights: w\n  probed 8 frames @ 64x32 (native)\n")
    tap.write("  [WARNING] careful\n    RVM continuous prepass: T=8\n    Hann stage1: chunk=4, stride=2, windows=2, x\n")
    alpha, fg = object(), object()
    for i in (1, 2):
        rep.frames_written(alpha, 4)
        rep.frames_written(fg, 4)  # same frames again: must not double count
        tap.write(f"      window {i}/2 [{4 * i - 4}:{4 * i}]\n")
    events = [json.loads(line) for line in buf.getvalue().splitlines()]
    stages = [e["stage"] for e in events if e["event"] == "stage"]
    assert stages == ["loading", "probing", "prepass", "keying", "finishing"]
    assert [e["message"] for e in events if e["event"] == "warning"] == ["careful"]
    progress = [e for e in events if e["event"] == "progress"]
    assert max(e["done"] for e in progress) == 8 and progress[-1]["total"] == 8
    assert progress[-1]["fraction"] == 1.0 and progress[-1]["windows"] == 2
    assert sum(e["event"] == "log" for e in events) == 7


def test_reporter_window_fallback():
    import io
    import json
    from justkey_gui.worker import Reporter
    buf = io.StringIO()
    rep = Reporter(buf, low_vram=False)  # counting stays False: write_many could not be wrapped
    for line in ("  probed 10 frames @ 8x8", "    Hann stage1: chunk=4, stride=2, windows=4", "      window 2/4 [2:6]"):
        rep.line(line)
    last = [json.loads(x) for x in buf.getvalue().splitlines()][-1]
    assert last["event"] == "progress" and last["fraction"] == 0.5 and last["done"] == 5


@pytest.mark.parametrize("mode,kind,words", [(1, "oom", "out of memory"), (2, "no_cuda", "NVIDIA GPU")])
def test_error_is_readable(qapp, fake, make_values, mode, kind, words):
    q = JobQueue()
    job = q.add(make_values(mode))
    assert q.wait_idle(60)
    assert job.state == JobState.FAILED
    assert job.error_kind == kind
    assert words in job.error
    assert "Traceback" in job.error_detail


def test_crash_fails_only_that_job(qapp, fake, make_values, tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    for suffix in TEMP_SUFFIXES:
        (cache / f"Sample{suffix}").write_bytes(b"x")
    q = JobQueue()
    crash = q.add(make_values(3))
    ok = q.add(make_values(0))
    assert ok.state == JobState.QUEUED
    assert q.wait_idle(90)
    assert crash.state == JobState.FAILED
    assert "crashed (exit code 3)" in crash.error
    assert "Loading CorridorKey" in crash.error_detail
    assert ok.state == JobState.DONE
    # Crashed while loading the model: the caches may belong to another render, so keep them.
    assert len(list(cache.iterdir())) == len(TEMP_SUFFIXES)


def test_cancel_running_job(qapp, fake, make_values, tmp_path):
    q = JobQueue(kill_grace_s=10)
    job = q.add(make_values(4))
    assert wait_for(qapp, lambda: job.stage == "keying")
    pid = job.pid
    t0 = time.monotonic()
    q.cancel(job.id)
    assert q.wait_idle(30)
    assert job.state == JobState.CANCELLED
    assert time.monotonic() - t0 < 10  # graceful: no SIGKILL needed
    assert (tmp_path / "out" / "finally_ran").exists()  # infer's finally blocks ran
    assert group_gone(pid)


def test_cancel_escalates_to_kill(qapp, fake, make_values, tmp_path):
    q = JobQueue(kill_grace_s=1)
    job = q.add(make_values(5))  # ignores SIGTERM
    assert wait_for(qapp, lambda: job.stage == "keying")
    cache = tmp_path / "cache"
    cache.mkdir(exist_ok=True)
    for suffix in TEMP_SUFFIXES:  # what a SIGKILLed render leaves behind
        (cache / f"Sample{suffix}").write_bytes(b"x")
    q.cancel(job.id)
    assert q.wait_idle(20)
    assert job.state == JobState.CANCELLED
    assert group_gone(job.pid)
    assert list(cache.iterdir()) == []  # killed mid-keying: its caches are swept


def test_cancel_queued_retry_remove(qapp, fake, make_values):
    q = JobQueue(autostart=False)
    a = q.add(make_values())
    b = q.add(make_values())
    q.cancel(b.id)
    assert b.state == JobState.CANCELLED and q.running() is None
    assert q.remove(b.id) and q.get(b.id) is None
    assert q.retry(a.id) is None  # only failed/cancelled jobs can be retried
    q.cancel(a.id)
    c = q.retry(a.id)
    assert c.id != a.id and c.state == JobState.QUEUED and c.values == a.values
    q.set_autostart(True)
    assert q.running() is c
    assert not q.remove(c.id)  # running jobs can't be removed
    assert q.wait_idle(60)
    assert c.state == JobState.DONE


def test_add_validates(qapp, make_values):
    q = JobQueue(autostart=False)
    v = make_values()
    v["input"] = "/nonexistent/clip.mov"
    with pytest.raises(ValueError, match="Input not found"):
        q.add(v)
    assert q.jobs() == []


def test_panel_offscreen(qapp, make_values):
    from justkey_gui.jobs_panel import JobsPanel, fmt_eta
    q = JobQueue(autostart=False)
    panel = JobsPanel(q)
    selected = []
    panel.job_selected.connect(selected.append)
    job = q.add(make_values(), name="clip A")
    assert panel.table.rowCount() == 1
    assert panel.table.item(0, 0).text() == "clip A"
    assert panel.table.item(0, 1).text() == "Queued"
    panel.table.selectRow(0)
    assert selected == [job]
    assert panel.cancel_btn.isEnabled() and not panel.retry_btn.isEnabled()
    panel.cancel_btn.click()
    assert job.state == JobState.CANCELLED and panel.retry_btn.isEnabled()
    job.state, job.error = JobState.FAILED, "The GPU ran out of memory."
    panel.refresh()
    assert panel.table.item(0, 1).text() == "The GPU ran out of memory."
    assert fmt_eta(125.4) == "2:05" and fmt_eta(None) == ""
    panel.remove_btn.click()
    assert panel.table.rowCount() == 0


def test_start_queue_runs_every_job_and_retry_errors_are_shown(qapp, fake, make_values, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    from justkey_gui.jobs_panel import JobsPanel
    q = JobQueue(autostart=False)
    panel = JobsPanel(q)
    jobs = [q.add(make_values()) for _ in range(3)]
    panel.start_btn.click()
    assert q.wait_idle(90)
    assert [j.state for j in jobs] == [JobState.DONE] * 3
    # A finished job the user isn't looking at must not hijack the viewer.
    seen = []
    panel.job_selected.connect(seen.append)
    other = q.add(make_values())
    assert q.wait_idle(60) and other.state == JobState.DONE and seen == []
    # Retry of a clip that has since vanished: a readable message, not an exception in a slot.
    gone = tmp_path / "gone.mov"
    gone.write_bytes(b"")
    v = make_values(2)
    v["input"] = str(gone)
    failed = q.add(v)
    assert q.wait_idle(60) and failed.state == JobState.FAILED
    gone.unlink()
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: shown.append(a[2]))
    panel.table.selectRow(q.jobs().index(failed))
    panel.retry_btn.click()
    assert shown and "not found" in shown[0]
    assert all(b.toolTip() for b in (panel.start_btn, panel.cancel_btn, panel.remove_btn,
                                     panel.retry_btn, panel.details_btn))

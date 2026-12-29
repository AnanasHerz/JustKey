"""Regressions for issues found in the independent review."""
import json

from PySide6.QtWidgets import QApplication, QMessageBox

from justkey_gui import options
from justkey_gui.jobs import Job, JobState
from justkey_gui.worker import clip_name


def _window(tmp_path):
    from justkey_gui.app import MainWindow
    return MainWindow(config_dir=tmp_path)


def test_batch_drop_does_not_copy_hints(qapp, sample, tmp_path, monkeypatch):
    win = _window(tmp_path)
    win.settings.set_values({"input": str(sample), "hint_video": str(sample), "hint_first_frame": str(sample)})
    added = []
    monkeypatch.setattr(win.queue, "add", lambda v, name=None: added.append(v))
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    win.queue_many([str(sample), str(sample)])
    assert len(added) == 2
    assert all(v["hint_video"] is None and v["hint_first_frame"] is None for v in added)
    assert all("--hint_video" not in options.build_argv(v) for v in added)
    win.queue.shutdown()


def test_selecting_unrendered_job_clears_the_after_view(qapp, sample, tmp_path):
    win = _window(tmp_path)
    done_dir = options.REPO_ROOT / "gui_test_output" / "timing"
    v = dict(options.defaults(), input=str(sample), output_dir=str(done_dir))
    done = Job(1, "a", v, [], state=JobState.DONE, outputs=["x"],
               log=["  probed 48 frames @ 2560x1536 (native 2560x1440, fps 60.00, start=239, pad=(0, 0))"])
    win.show_job(done)
    if win.viewer._after is not None:  # the timing render exists on this machine
        assert win.viewer._after.offset == 239  # render started mid-clip: frames line up
    queued = Job(2, "b", dict(v, output_dir=str(tmp_path / "nothing")), [])
    win.show_job(queued)
    assert win.viewer._after is None
    win.queue.shutdown()


def test_clip_name_matches_infer_naming():
    assert clip_name("/x/shot010/input.mov") == "shot010"
    assert clip_name("/x/Sample.mov") == "Sample"


def test_bad_presets_are_reported_not_half_applied(qapp, tmp_path):
    from justkey_gui.settings_panel import SettingsPanel
    p = SettingsPanel(presets_dir=tmp_path)
    (tmp_path / "list.json").write_text("[1, 2]")
    (tmp_path / "bad.json").write_text(json.dumps({"crf": "abc", "despill_strength": 0.1}))
    seen = []
    p.changed.connect(seen.append)
    for name in ("list", "bad"):
        try:
            p.load_preset(name)
            raise AssertionError("expected ValueError")
        except ValueError:
            pass
    assert p.values()["despill_strength"] == 0.1 and p.values()["crf"] == 12
    assert seen  # warnings/enabled states refreshed even though one value was bad
    QApplication.processEvents()


def test_codec_choices_fit_mp4_and_threads_min():
    assert set(options.BY_DEST["ffmpeg_codec"].choices) <= {"prores_ks", "libx264", "libx265"}  # worker: prores -> .mov
    assert options.BY_DEST["ffmpeg_threads"].minimum == 1


def test_worker_writes_prores_movies_as_mov(tmp_path, monkeypatch):
    import subprocess
    import numpy as np
    from corridorkey import video_io
    from justkey_gui.worker import use_prores
    monkeypatch.setattr(video_io.ThreadedVideoWriter, "_start", video_io.ThreadedVideoWriter._start)  # undone after
    use_prores(None, 4)  # a Reporter is only needed if patching fails
    expect = {  # (name, channels, codec) -> what lands on disk
        ("Clip_fg.mp4", 3, "prores_ks"): ("Clip_fg.mov", "prores,4444,yuv444p12le,3"),
        ("Clip_cutout.mov", 4, "libx264"): ("Clip_cutout.mov", "prores,4444,yuva444p12le,3"),  # always ProRes
        ("Clip_alpha.mp4", 3, "libx264"): ("Clip_alpha.mp4", "h264,High 4:4:4 Predictive,yuv444p10le,3"),
    }
    for (name, channels, codec), (out, want) in expect.items():
        w = video_io.ThreadedVideoWriter(str(tmp_path / name), 59.94, (64, 32), video_io.WriterConfig(codec=codec),
                                         channels=channels)
        w.write_many(np.full((3, 32, 64, channels), 30000, np.uint16))
        w.release()
        probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                                "stream=codec_name,profile,pix_fmt,nb_read_frames", "-of", "csv=p=0",
                                str(tmp_path / out)], capture_output=True, text=True).stdout.strip()
        assert probe == want, (name, probe)
    assert not (tmp_path / "Clip_fg.mp4").exists()

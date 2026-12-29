"""Settings auto-save, reset confirmation, and the Quick check job (no GPU needed here)."""
import json

import cv2
import numpy as np
from PySide6.QtWidgets import QMessageBox

from justkey_gui import options
from justkey_gui.jobs import JobState
from justkey_gui.settings_panel import SettingsPanel, _settings_only


def test_settings_save_themselves_and_come_back(qapp, tmp_path, sample):
    f = tmp_path / "settings.json"
    p = SettingsPanel(presets_dir=tmp_path / "presets", settings_file=f)
    assert p.settings() == _settings_only(options.defaults())
    p.control("cutout_linear").setChecked(True)  # a user edit
    assert p._save_timer.isActive()  # saved half a second later
    p.set_values({"despill_strength": 0.8, "input": str(sample)})
    p.save_settings()
    data = json.loads(f.read_text())
    assert data["cutout_linear"] is True and data["despill_strength"] == 0.8 and "input" not in data
    p.deleteLater()

    again = SettingsPanel(presets_dir=tmp_path / "presets", settings_file=f)
    v = again.values()
    assert v["cutout_linear"] is True and v["despill_strength"] == 0.8 and not v["input"]
    again.deleteLater()

    f.write_text("{not json")  # a broken file just means defaults
    broken = SettingsPanel(presets_dir=tmp_path / "presets", settings_file=f)
    assert broken.settings() == _settings_only(options.defaults())
    broken.deleteLater()


def test_reset_asks_only_when_settings_would_be_lost(qapp, tmp_path, monkeypatch, sample):
    asked, answer = [], [QMessageBox.No]
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a[2]) or answer[0])
    p = SettingsPanel(presets_dir=tmp_path / "presets")
    p.set_values({"input": str(sample)})

    p._ask_reset()
    assert asked == []  # already at the defaults: nothing to lose

    p.set_values({"cutout_linear": True})
    p._ask_reset()
    assert len(asked) == 1 and "aren't saved as a preset" in asked[0]
    assert p.values()["cutout_linear"] is True  # answered No: kept
    answer[0] = QMessageBox.Yes
    p._ask_reset()
    assert p.values()["cutout_linear"] is False and p.values()["input"] == str(sample)  # clip kept

    asked.clear()
    p.set_values({"cutout_linear": True})
    p.save_preset("Mine")
    p._ask_reset()
    assert asked == []  # saved as a preset: no question
    assert p.values()["cutout_linear"] is False
    assert "Mine" in p.preset_names() and p._preset_box.currentIndex() == -1  # kept, just not current
    p.deleteLater()


def test_extract_frame_is_exactly_the_viewer_frame(sample, tmp_path):
    from justkey_gui.app import extract_frame
    out = extract_frame(str(sample), 200, tmp_path, "Sample")
    cap = cv2.VideoCapture(str(out))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 1
    got = cap.read()[1].astype(np.int16)
    cap.release()
    ref = cv2.VideoCapture(str(sample))
    ref.set(cv2.CAP_PROP_POS_FRAMES, 199)
    diffs = [np.abs(got - ref.read()[1]).mean() for _ in range(3)]  # frames 199, 200, 201
    ref.release()
    assert diffs[1] < 0.01 and diffs[1] < diffs[0] and diffs[1] < diffs[2], diffs


def test_quick_check_queues_one_frame_and_shows_it_on_that_frame(qapp, tmp_path, sample):
    from justkey_gui.app import MainWindow
    win = MainWindow(config_dir=tmp_path)
    try:
        win.queue.set_autostart(False)  # no real render here (see test_jobs_e2e for that)
        win.settings.set_values({"input": str(sample), "hint_first_frame": None})
        win.viewer.set_frame(42)
        job = win.quick_check()
        v = job.values
        assert v["quick_source"] == str(sample) and v["quick_frame"] == 42
        assert v["input"].endswith("input/Sample.mov") and str(tmp_path / "cache" / "quick_check") in v["output_dir"]
        assert v["num_frames"] == -1 and v["start_mode"] == "begin" and "--input" in job.argv
        assert job.name == "Quick check: Sample.mov, frame 43"

        win.viewer.set_debug(True)
        assert not win.quick_btn.isEnabled()  # greyed out in debug mode
        win.viewer.set_debug(False)
        assert win.quick_btn.isEnabled()

        # pretend it finished: the result sits on frame 43 of the original clip
        out = tmp_path / "cache" / "quick_check" / "Sample_frame43" / "output"
        out.mkdir(parents=True)
        frame = cv2.VideoCapture(v["input"]).read()[1]
        w = cv2.VideoWriter(str(out / "Sample_fg.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 60, frame.shape[1::-1])
        w.write(frame)
        w.release()
        job.state = JobState.DONE
        win.show_job(job)
        assert win.viewer._before.path == str(sample) and win.viewer._after.offset == 42
        assert win.viewer._outputs.count() == 1

        win.viewer.set_frame(100)
        newer = win.quick_check()  # a new quick check: the last one leaves the preview right away
        assert win.viewer._after is None and win.viewer._outputs.count() == 0
        win._on_job_finished(job)  # the old one reporting late doesn't come back either
        assert win.viewer._after is None
        assert newer.values["quick_frame"] == 100 and win._last_quick is newer
    finally:
        win.close()


def test_frame_folder_options_are_only_editable_when_they_apply(qapp, tmp_path, sample):
    p = SettingsPanel(presets_dir=tmp_path / "presets")
    group = [o.dest for o in options.OPTIONS if o.group == "input"]
    assert group[:2] == ["input", "frame_dir_fps"] and options.BY_DEST["frame_dir_fps"].label == "Output FPS"
    assert group[group.index("exr_dtype") + 1] == "frame_dir_linear"  # right under EXR precision
    spin, linear = p.control("frame_dir_fps"), p.control("frame_dir_linear")
    assert not spin.isEnabled() and not linear.isEnabled()  # no clip yet

    cap = cv2.VideoCapture(str(sample))
    frames = [cap.read()[1] for _ in range(2)]
    cap.release()
    many, one = tmp_path / "many", tmp_path / "one"
    many.mkdir(), one.mkdir()
    for i, f in enumerate(frames):
        cv2.imwrite(str(many / f"f{i:04d}.png"), f)
    cv2.imwrite(str(one / "f0000.png"), frames[0])

    p.set_values({"input": str(many)})
    assert spin.isEnabled() and not linear.isEnabled()  # PNGs are never linear
    linear.setChecked(True)  # e.g. left on from an EXR job: must not reach infer.py
    assert "--frame_dir_linear" not in options.build_argv(p.values())
    spin.setValue(59.94)  # the user types the rate of their frames
    assert p.values()["frame_dir_fps"] == 59.94
    assert options.build_argv(p.values())[2:4] == ["--frame_dir_fps", "59.94"]

    p.set_values({"input": str(sample)})  # a video brings its own rate
    fps = cv2.VideoCapture(str(sample)).get(cv2.CAP_PROP_FPS)
    assert not spin.isEnabled() and abs(spin.value() - fps) < 1e-3
    assert "--frame_dir_fps" not in options.build_argv(p.values())  # infer.py reads the video's own

    for single in (one, one / "f0000.png"):  # one image: nothing to time
        p.set_values({"input": str(single)})
        assert not spin.isEnabled() and not linear.isEnabled()

    exr = tmp_path / "exr"
    exr.mkdir()
    for i in range(2):
        (exr / f"f{i:04d}.exr").touch()  # only the names matter for the greying
    p.set_values({"input": str(exr)})
    assert spin.isEnabled() and linear.isEnabled()
    assert "--frame_dir_linear" in options.build_argv(p.values())
    p.deleteLater()

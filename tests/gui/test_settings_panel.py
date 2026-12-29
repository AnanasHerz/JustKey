import json

import pytest
from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import QComboBox, QLabel, QPushButton

from justkey_gui import options
from justkey_gui.settings_panel import SettingsPanel


@pytest.fixture
def panel(qapp, tmp_path):
    p = SettingsPanel(presets_dir=tmp_path / "presets")
    yield p
    p.deleteLater()


def _mime(paths):
    m = QMimeData()
    m.setUrls([QUrl.fromLocalFile(str(p)) for p in paths])
    return m


def _drop(widget, paths):
    mime = _mime(paths)  # keep a reference: the event doesn't own it
    widget.dropEvent(QDropEvent(QPointF(5, 5), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier))


def _pick(combo, value):
    combo.setCurrentIndex(combo.findData(value))


def test_defaults_round_trip(panel, sample, out_dir):
    assert panel.values() == options.defaults()
    before = panel.values()
    panel.set_values(before)
    assert panel.values() == before
    panel.set_values({"input": str(sample), "output_dir": str(out_dir), "not_an_option": 1})
    ref = dict(options.defaults(), input=str(sample), output_dir=str(out_dir))
    assert options.build_argv(panel.values()) == options.build_argv(ref) == [
        "--input", str(sample), "--output_dir", str(out_dir), "--outputs", "cutout", "--ffmpeg_codec", "prores_ks"]


def test_every_option_has_a_control_with_tooltip(panel):
    for o in options.OPTIONS:
        assert panel.control(o.dest).toolTip() == o.tooltip, o.dest
    assert panel.control("hann_chunk").value() == 48 and panel.control("hann_stride").value() == 24
    assert panel.control("num_frames").text() == "All"
    nr = panel.control("native_resolution")
    assert nr.isChecked() and not nr.isEnabled()


def test_slider_spin_sync(panel):
    got = []
    panel.changed.connect(got.append)
    spin, slider = panel.control("despill_strength"), panel._sliders["despill_strength"]
    slider.setValue(80)
    assert spin.value() == pytest.approx(0.8)
    assert got[-1]["despill_strength"] == 0.8
    spin.setValue(0.25)
    assert slider.value() == 25
    panel._sliders["hann_chunk"].setValue(79)
    assert panel.control("hann_chunk").value() == 80
    # off-grid typed value is not snapped by the slider
    panel.control("low_vram_mlp_chunk_tokens").setValue(5000)
    assert panel.values()["low_vram_mlp_chunk_tokens"] == 5000
    assert "seed" not in panel._sliders and "num_frames" not in panel._sliders


def test_enabled_when(panel):
    assert not panel.control("hann_chunk").isEnabled()
    _pick(panel.control("memory_mode"), "manual")
    assert panel.control("hann_chunk").isEnabled() and panel.control("low_vram").isEnabled()
    panel.set_values({"memory_mode": "auto"})
    assert not panel.control("hann_stride").isEnabled()

    assert not panel.control("exr_dtype").isEnabled() and panel.control("ffmpeg_threads").isEnabled()
    _pick(panel.control("output_format"), "exr")
    assert panel.control("exr_dtype").isEnabled() and not panel.control("ffmpeg_threads").isEnabled()

    _pick(panel.control("output_format"), "video")
    assert not panel.control("crf").isEnabled() and panel.control("prores_quality").isEnabled()  # ProRes default
    _pick(panel.control("ffmpeg_codec"), "libx265")
    assert panel.control("crf").isEnabled() and panel.control("pix_fmt").isEnabled()

    panel.control("no_carry_hint").setChecked(True)
    assert not panel.control("carry_hint_quality").isEnabled()
    assert not panel.control("native_resolution").isEnabled()  # fixed stays disabled


def test_reset_keeps_per_clip(panel, sample):
    got = []
    panel.changed.connect(got.append)
    panel.set_values({"input": str(sample), "hint_video": str(sample), "despill_strength": 0.1,
                      "outputs": ["cutout"], "memory_mode": "manual", "bitrate": "50M"})
    assert len(got) == 1
    panel.reset_to_defaults()
    v, d = panel.values(), options.defaults()
    assert v["input"] == v["hint_video"] == str(sample)
    assert v["output_dir"] == str(sample.parent / f"{sample.stem}_JustKey")
    assert {k: v[k] for k in d if k not in options.PER_CLIP} == {k: d[k] for k in d if k not in options.PER_CLIP}
    assert got[-1] == v


def test_presets_round_trip(panel, sample, tmp_path):
    panel.set_values({"despill_strength": 0.3, "crf": 18, "outputs": ["alpha", "checker"],
                      "input": str(sample)})
    path = panel.save_preset("My look / v2")
    assert path.parent == tmp_path / "presets" and path.exists()
    data = json.loads(path.read_text())
    assert not set(options.PER_CLIP) & data.keys()
    assert panel.preset_names() == [path.stem]

    panel.reset_to_defaults()
    assert panel.values()["despill_strength"] == 0.5
    data["bogus_key"] = 123
    path.write_text(json.dumps(data))
    panel.load_preset("My look / v2")
    v = panel.values()
    assert (v["despill_strength"], v["crf"], v["outputs"], v["input"]) == (0.3, 18, ["alpha", "checker"], str(sample))

    panel.delete_preset("My look / v2")
    assert panel.preset_names() == [] and not path.exists()


def test_input_autofills_output_dir(panel, sample, out_dir):
    inp = panel.control("input")
    inp.setText(str(sample))
    assert panel.values()["output_dir"] == str(sample.parent / f"{sample.stem}_JustKey")
    inp.setText(str(sample.parent / "other.mov"))  # still the auto value -> follows the input
    assert panel.values()["output_dir"] == str(sample.parent / "other_JustKey")
    panel.control("output_dir").setText(str(out_dir))  # user's own choice is kept
    inp.setText(str(sample))
    assert panel.values()["output_dir"] == str(out_dir)


def test_drops(panel, sample, out_dir):
    got = []
    panel.clips_dropped.connect(got.append)
    _drop(panel, [sample, out_dir])
    assert got == [[str(sample), str(out_dir)]] and panel.values()["input"] is None
    _drop(panel, [sample])
    assert panel.values()["input"] == str(sample) and len(got) == 1
    assert panel.values()["output_dir"].endswith(f"{sample.stem}_JustKey")
    # a path field takes one dropped path, but leaves multi-file drops to the panel
    _drop(panel.control("hint_video"), [sample])
    assert panel.values()["hint_video"] == str(sample)
    mime = _mime([sample, out_dir])
    enter = QDragEnterEvent(QPointF(5, 5), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
    panel.control("input").dragEnterEvent(enter)
    assert not enter.isAccepted()


def test_warnings_box(panel):
    panel.show()
    box = panel.findChild(QLabel, "warnings")
    assert not box.isVisible()
    panel.set_warnings(["Input not found: x.mov", "Pick at least one output."])
    assert box.isVisible() and "Input not found" in box.text() and "Pick at least" in box.text()
    panel.set_warnings([])
    assert not box.isVisible()


def test_sections_and_extras(panel):
    panel.show()
    assert panel.control("despill_strength").isVisibleTo(panel)
    assert not panel.control("num_frames").isVisibleTo(panel)    # advanced group starts collapsed
    assert not panel.control("stage2_batch").isVisibleTo(panel)  # option in the "More…" sub-section
    assert panel.control("low_vram").isVisibleTo(panel)

    hann = panel.control("hann_chunk").parentWidget().findChild(QComboBox)
    hann.textActivated.emit("Low (8/4)")
    assert (panel.values()["hann_chunk"], panel.values()["hann_stride"]) == (8, 4)
    rough = next(b for b in panel.findChildren(QPushButton) if b.text() == "Rough automatic hint")
    rough.click()
    assert panel.values()["hint_quality"] == 0.75

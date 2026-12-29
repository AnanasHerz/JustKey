"""Every infer.py CLI argument must map to a GUI control, and vice versa."""
import argparse
import runpy
import sys
from pathlib import Path

import pytest

from justkey_gui import options


class _Captured(Exception):
    def __init__(self, parser):
        self.parser = parser


def infer_parser() -> argparse.ArgumentParser:
    """Run infer.py's main() up to parse_args and grab the real parser."""
    def capture(self, *a, **k):
        raise _Captured(self)
    orig = argparse.ArgumentParser.parse_args
    argparse.ArgumentParser.parse_args = capture
    try:
        runpy.run_path(str(options.INFER_SCRIPT), run_name="__main__")
    except _Captured as c:
        return c.parser
    finally:
        argparse.ArgumentParser.parse_args = orig
    pytest.fail("infer.py never called parse_args")


@pytest.fixture(scope="module")
def cli_actions():
    p = infer_parser()
    return {a.dest: a for a in p._actions if not isinstance(a, argparse._HelpAction)}


def test_no_unmapped_cli_options(cli_actions):
    mapped = {o.dest for o in options.OPTIONS if not o.gui_only}
    unmapped = sorted(set(cli_actions) - mapped)
    stale = sorted(mapped - set(cli_actions))
    print(f"\nCLI options: {len(cli_actions)}, mapped: {len(mapped & set(cli_actions))}, unmapped: {len(unmapped)}")
    assert unmapped == [], f"infer.py options without a GUI control: {unmapped}"
    assert stale == [], f"GUI controls for options infer.py no longer has: {stale}"


def test_defaults_and_choices_match_cli(cli_actions):
    for o in options.OPTIONS:
        if o.gui_only:
            continue
        a = cli_actions[o.dest]
        cli_default = a.default
        gui_default = list(o.default) if isinstance(o.default, tuple) else o.default
        if o.dest == "outputs":  # nargs=* default None means "alpha fg" (see _parse_outputs)
            cli_default = ["alpha", "fg"]
        assert gui_default == cli_default, f"{o.dest}: GUI default {gui_default!r} != CLI {cli_default!r}"
        if a.choices:
            assert tuple(o.choices) == tuple(a.choices), f"{o.dest} choices differ"
        assert a.required == o.required, f"{o.dest} required differs"


def test_build_argv_parses_with_real_parser(cli_actions, sample):
    p = infer_parser()
    v = options.defaults()
    v.update(input=str(sample), output_dir="out", memory_mode="manual", outputs=["cutout", "checker"],
             bitrate="40M", low_vram=True, output_format="exr", exr_dtype="float", num_frames=10)
    ns = p.parse_args(options.build_argv(v))
    assert ns.input == str(sample) and ns.hann_chunk == 48 and ns.hann_stride == 24 and ns.low_vram
    assert sorted(ns.outputs) == ["checker", "cutout"] and ns.exr_dtype == "float" and ns.num_frames == 10
    # Defaults must leave the parser's defaults (so auto VRAM stays on).
    d = options.defaults()
    d.update(input=str(sample), output_dir="out")
    assert options.build_argv(d) == ["--input", str(sample), "--output_dir", "out", "--outputs", "cutout", "--ffmpeg_codec", "prores_ks"]  # JustKey picks
    ns = p.parse_args(options.build_argv(d))
    assert ns.hann_chunk is None and ns.hann_stride is None and not ns.low_vram


def test_every_cli_option_has_a_widget(qapp, cli_actions, tmp_path):
    from justkey_gui.settings_panel import SettingsPanel
    panel = SettingsPanel(presets_dir=tmp_path)
    missing = [d for d in cli_actions if panel.control(d) is None]
    assert missing == [], f"no widget for {missing}"
    assert set(panel.values()) >= set(cli_actions)


def test_options_doc_lists_every_flag():
    doc = (options.REPO_ROOT / "docs/gui/OPTIONS.md").read_text()
    missing = [o.flag for o in options.OPTIONS if o.flag and f"`{o.flag}`" not in doc]
    assert missing == [], f"OPTIONS.md is missing {missing} (regenerate with python -m justkey_gui.options)"

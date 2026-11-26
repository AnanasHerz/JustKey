"""Offscreen launch checks (QT_QPA_PLATFORM=offscreen)."""
import os
import subprocess
import sys

from PySide6.QtCore import QtMsgType, qInstallMessageHandler
from PySide6.QtWidgets import QApplication

from justkey_gui import options

# Printed by Qt's offscreen platform plugin itself, not by the app.
OFFSCREEN_NOISE = {"This plugin does not support propagateSizeHints()"}


def test_module_launches_offscreen(tmp_path):
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", XDG_CONFIG_HOME=str(tmp_path / "config"),
               XDG_CACHE_HOME=str(tmp_path / "cache"))
    r = subprocess.run([sys.executable, "-m", "justkey_gui", "--smoke"], cwd=options.REPO_ROOT,
                       env=env, capture_output=True, text=True, timeout=60)
    out = r.stdout + r.stderr
    assert r.returncode == 0, out
    for bad in ("Traceback", "Error", "QWidget::", "QLayout", "QObject::", "Cannot "):
        assert bad not in out, f"launch printed {bad!r}:\n{out}"


def test_main_window_offscreen(qapp, sample, tmp_path):
    from justkey_gui.app import MainWindow
    messages = []
    old = qInstallMessageHandler(lambda mode, ctx, msg: messages.append((mode, msg)))
    try:
        win = MainWindow(config_dir=tmp_path)
        win.show()
        QApplication.processEvents()
        win.settings.set_values({"input": str(sample)})
        QApplication.processEvents()
        win._update_warnings()
        v = win.settings.values()
        assert v["input"] == str(sample) and v["output_dir"]
        assert win.viewer.frame_count() > 0
        assert options.build_argv(v)[:2] == ["--input", str(sample)]
        win.close()
        QApplication.processEvents()
    finally:
        qInstallMessageHandler(old)
    bad = [m for mode, m in messages
           if mode in (QtMsgType.QtWarningMsg, QtMsgType.QtCriticalMsg, QtMsgType.QtFatalMsg)
           and m not in OFFSCREEN_NOISE]
    assert bad == [], bad


def test_settings_dock_opens_wide_enough_for_every_row(qapp, tmp_path):
    from justkey_gui.app import MainWindow
    import time
    win = MainWindow(config_dir=tmp_path)
    win.show()
    for _ in range(10):  # let the layouts settle
        QApplication.processEvents()
        time.sleep(0.02)
    scroll = win.settings._scroll
    hidden = [b for b in win.settings._section_bodies if b.isHidden()]
    try:
        assert hidden  # some sections start collapsed
        assert scroll.viewport().width() >= scroll.widget().sizeHint().width()
        io_body = win.settings._section_bodies[0]  # the open "Input & Output" section really shows its rows
        assert io_body.height() >= io_body.sizeHint().height() > 50
        for b in hidden:  # open them all: still nothing cut off on the right
            b.setVisible(True)
        QApplication.processEvents()
        assert scroll.viewport().width() >= scroll.widget().sizeHint().width()
    finally:
        win.close()

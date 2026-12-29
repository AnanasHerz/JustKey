"""The light and dark looks: readable text, both apply, and the main window's empty states."""
import pytest
from PySide6.QtWidgets import QApplication, QPushButton

from justkey_gui import theme


def _luminance(colour):
    rgb = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


@pytest.mark.parametrize("colours", (theme.LIGHT, theme.DARK), ids=("light", "dark"))
def test_text_is_readable(colours):
    pairs = [(t, b) for t in ("text", "muted") for b in ("window", "panel", "surface", "hover")]
    pairs += [("disabled", b) for b in ("window", "panel", "surface")]
    pairs += [("on_accent", "accent"), ("on_accent", "accent_hover"), ("accent_text", "accent_soft"),
              ("text", "accent_soft"), ("text", "progress"), ("warn_text", "warn_bg")]
    for text, background in pairs:
        hi, lo = sorted((_luminance(colours[text]), _luminance(colours[background])), reverse=True)
        assert (hi + 0.05) / (lo + 0.05) >= 4.5, (text, background)


def test_both_looks_apply_and_retint_icons(qapp):
    button = QPushButton("Render")
    button.setProperty("primary", True)
    theme.set_icon(button, "play")
    button.show()
    try:
        for dark, colours in ((True, theme.DARK), (False, theme.LIGHT)):
            theme.apply(qapp, dark)
            QApplication.processEvents()
            shot = button.grab().toImage()
            assert shot.pixelColor(shot.width() // 2, 4).name().upper() == colours["accent"]
            icon = button.icon().pixmap(96).toImage()
            assert icon.pixelColor(icon.width() * 2 // 5, icon.height() // 2).name().upper() == colours["on_accent"]
    finally:
        theme.apply(qapp, False)
        button.deleteLater()


def test_empty_preview_invites_and_empty_queue_is_one_line(qapp, sample, tmp_path, monkeypatch):
    from justkey_gui.app import MainWindow, QFileDialog
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(sample), ""))
    win = MainWindow(config_dir=tmp_path)
    win.queue.set_autostart(False)
    win.show()
    QApplication.processEvents()
    try:
        assert win.jobs.height() == 0 and not win.jobs.start_btn.isVisible()
        assert win.viewer._empty.isVisible()
        win.viewer._empty.findChild(QPushButton).click()
        assert win.settings.values()["input"] == str(sample) and not win.viewer._empty.isVisible()

        job = win.queue_current()
        QApplication.processEvents()
        QApplication.processEvents()
        assert win.jobs.table.height() > 80 and win.jobs.start_btn.isVisible()
        win.queue.remove(job.id)
        win.jobs.refresh()
        QApplication.processEvents()
        assert win.jobs.height() == 0
    finally:
        win.close()

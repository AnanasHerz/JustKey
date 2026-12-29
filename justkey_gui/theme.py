"""JustKey's look: one Qt style sheet with a light and a dark colour set, following the system setting.

Widgets are styled by type, so new ones match on their own. Extra looks are switched on with a dynamic
property, set before the widget is first shown, e.g. `button.setProperty("primary", True)`:

  primary   QPushButton: the filled accent button (Render only)
  quiet     QPushButton: no frame until hovered
  checkable QToolButton, QPushButton: needs no property, a checked one gets the accent tint
  heading   QLabel: serif title;  muted  QLabel: secondary text
  card      QFrame: rounded panel;  panel  sidebar-coloured background (needs WA_StyledBackground)

`set_icon(button, "play")` shows assets/play.svg tinted for the current colours.
"""
from __future__ import annotations

from pathlib import Path
from string import Template

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QPalette, QPixmap
from PySide6.QtWidgets import QApplication

ASSETS = Path(__file__).with_name("assets")

LIGHT = dict(
    window="#FAF9F5", panel="#F3F1EA", surface="#FFFFFF", hover="#ECE9DF", border="#E2DED2", line="#CFCABB",
    text="#1F1E1D", muted="#5F5D55", disabled="#6F6D64",
    accent="#B85A38", accent_hover="#A34E2F", on_accent="#FFFFFF", accent_soft="#F7E4DB", accent_text="#A34A28",
    progress="#EDBBA5", warn_bg="#FBF0D2", warn_text="#5C4300", warn_line="#E3CB8A")
DARK = dict(
    window="#262624", panel="#1F1E1D", surface="#30302E", hover="#3A3A37", border="#3E3D39", line="#57554F",
    text="#F2F0E8", muted="#BDBAAE", disabled="#9F9C91",
    accent="#D97757", accent_hover="#E08B6D", on_accent="#1F1E1D", accent_soft="#4A3128", accent_text="#F0A98E",
    progress="#8A4A33", warn_bg="#3B3220", warn_text="#F2D58A", warn_line="#6B5A2E")

QSS = Template("""
* { outline: none; }
QWidget { color: $text; }
QWidget:disabled { color: $disabled; }
QMainWindow, QDialog { background: $window; }
QWidget[panel="true"] { background: $panel; }
QFrame[card="true"] { background: $surface; border: 1px solid $border; border-radius: 10px; }
QLabel[heading="true"] { font-family: "Source Serif 4", "Source Serif Pro", "Noto Serif", "Georgia", "DejaVu Serif", serif;
    font-size: 14pt; }
QLabel[muted="true"] { color: $muted; }
QLabel#warnings { background: $warn_bg; color: $warn_text; border: 1px solid $warn_line; border-radius: 8px;
    padding: 8px 10px; }
QFrame#emptyState { background: $window; }
QFrame#emptyState QFrame#dropZone { border: 2px dashed $line; border-radius: 12px; }
QFrame#emptyState QLabel[heading="true"] { font-size: 20pt; }
QToolTip { background: $surface; color: $text; border: 1px solid $line; padding: 5px 7px; }

QMenuBar { background: $window; padding: 2px 6px; }
QMenuBar::item { background: transparent; padding: 5px 10px; border-radius: 6px; }
QMenuBar::item:selected { background: $hover; }
QMenu { background: $surface; border: 1px solid $line; padding: 5px; }
QMenu::item { padding: 6px 26px 6px 12px; border-radius: 6px; }
QMenu::item:selected { background: $hover; }
QMenu::separator { height: 1px; background: $border; margin: 5px 8px; }
QToolBar { background: $window; border: none; border-bottom: 1px solid $border; padding: 6px 10px; spacing: 8px; }
QStatusBar { background: $window; color: $muted; border-top: 1px solid $border; }
QStatusBar QLabel { color: $muted; padding: 3px 10px; }
QStatusBar::item { border: none; }
QMainWindow::separator { background: $panel; width: 5px; height: 5px; }
QMainWindow::separator:hover { background: $accent; }

QPushButton { background: $surface; border: 1px solid $line; border-radius: 8px; padding: 6px 13px; }
QPushButton:hover { background: $hover; }
QPushButton:pressed { background: $border; }
QPushButton:checked { background: $accent_soft; color: $accent_text; border-color: $accent; }
QPushButton:focus { border: 2px solid $accent; padding: 5px 12px; }
QPushButton:disabled { background: transparent; border-color: $border; }
QPushButton[quiet="true"] { background: transparent; border-color: transparent; }
QPushButton[quiet="true"]:hover { background: $hover; }
QPushButton[quiet="true"]:focus { border-color: $accent; }
QPushButton[primary="true"] { background: $accent; color: $on_accent; border: 1px solid $accent; font-weight: 600;
    padding: 6px 22px; }
QPushButton[primary="true"]:hover { background: $accent_hover; }
QPushButton[primary="true"]:focus { border: 2px solid $text; padding: 5px 21px; }
QPushButton[primary="true"]:disabled { background: $panel; color: $disabled; border-color: $border; }

QToolButton { background: transparent; border: 1px solid transparent; border-radius: 8px; padding: 5px 9px; }
QToolButton:hover { background: $hover; }
QToolButton:pressed { background: $border; }
QToolButton:checked { background: $accent_soft; color: $accent_text; border-color: $accent; }
QToolButton:focus { border: 2px solid $accent; padding: 4px 8px; }
QToolButton[section="true"] { background: transparent; color: $text; border-color: transparent; font-weight: 600;
    padding: 8px 6px; }
QToolButton[section="true"]:hover { background: $hover; }
QToolButton[section="true"]:focus { border: 2px solid $accent; padding: 7px 5px; }
QToolButton::down-arrow { image: url("$assets/chevron-down.svg"); }
QToolButton::right-arrow { image: url("$assets/chevron-right.svg"); }

QLineEdit, QAbstractSpinBox, QComboBox, QPlainTextEdit { background: $surface; border: 1px solid $line;
    border-radius: 8px; padding: 5px 8px; placeholder-text-color: $muted; selection-background-color: $accent;
    selection-color: $on_accent; }
QLineEdit:focus, QAbstractSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus { border: 2px solid $accent;
    padding: 4px 7px; }
QLineEdit:disabled, QAbstractSpinBox:disabled, QComboBox:disabled { background: $panel; border-color: $border; }
QAbstractSpinBox { qproperty-alignment: AlignRight; }  /* Qt ignores its left padding */
QAbstractSpinBox QLineEdit, QComboBox QLineEdit { border: none; background: transparent; }
QAbstractSpinBox::up-button { subcontrol-position: top right; width: 20px; border: none; margin: 2px 2px 0 0; }
QAbstractSpinBox::down-button { subcontrol-position: bottom right; width: 20px; border: none; margin: 0 2px 2px 0; }
QAbstractSpinBox::up-button:hover, QAbstractSpinBox::down-button:hover { background: $hover; border-radius: 4px; }
QAbstractSpinBox::up-arrow { image: url("$assets/chevron-up.svg"); width: 11px; height: 11px; }
QAbstractSpinBox::down-arrow { image: url("$assets/chevron-down.svg"); width: 11px; height: 11px; }
QComboBox::drop-down { border: none; width: 26px; }
QComboBox::down-arrow { image: url("$assets/chevron-down.svg"); width: 14px; height: 14px; }
QComboBoxPrivateContainer { background: $surface; border: 1px solid $line; }
QComboBox QAbstractItemView { background: $surface; border: none; }

QCheckBox { spacing: 8px; padding: 3px; border: 1px solid transparent; border-radius: 6px; }
QCheckBox:focus { border-color: $accent; }
QCheckBox::indicator { width: 16px; height: 16px; border: 1px solid $muted; border-radius: 5px; background: $surface; }
QCheckBox::indicator:hover { border-color: $accent; }
QCheckBox::indicator:checked { background: $accent; border-color: $accent; image: url("$assets/check.svg"); }
QCheckBox::indicator:disabled { background: $panel; border-color: $line; }
QCheckBox::indicator:checked:disabled { background: $disabled; border-color: $disabled; }

QSlider { min-height: 22px; }
QSlider::groove:horizontal { height: 4px; border-radius: 2px; background: $line; }
QSlider::sub-page:horizontal { border-radius: 2px; background: $accent; }
QSlider::handle:horizontal { width: 14px; height: 14px; margin: -6px 0; border: 1px solid $muted; border-radius: 8px;
    background: #FFFFFF; }
QSlider::handle:horizontal:hover, QSlider::handle:horizontal:focus { border: 3px solid $accent; width: 10px;
    height: 10px; }
QSlider::sub-page:horizontal:disabled { background: $line; }
QSlider::handle:horizontal:disabled { background: $panel; border-color: $line; }

QScrollArea, QScrollArea > QWidget > QWidget[panel="true"] { background: transparent; border: none; }
QScrollBar:vertical { background: transparent; width: 12px; margin: 0; }
QScrollBar:horizontal { background: transparent; height: 12px; margin: 0; }
QScrollBar::handle { background: $line; border-radius: 4px; margin: 2px; }
QScrollBar::handle:vertical { min-height: 32px; }
QScrollBar::handle:horizontal { min-width: 32px; }
QScrollBar::handle:hover { background: $muted; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }

QTableView { background: $surface; border: 1px solid $border; border-radius: 10px;
    selection-background-color: $accent_soft; selection-color: $text; }
QTableView::item { padding: 0 8px; border-bottom: 1px solid $border; }
QTableView::item:selected { background: $accent_soft; color: $text; }
QHeaderView, QHeaderView::section { background: transparent; }
QHeaderView::section { color: $muted; border: none; border-bottom: 1px solid $line; padding: 6px 11px; }
QProgressBar { background: $hover; border: none; border-radius: 6px; text-align: center; margin: 8px 6px; }
QProgressBar::chunk { background: $progress; border-radius: 6px; }
""")

_colors = LIGHT


def set_icon(button, name: str):
    """Show assets/<name>.svg on `button` in its text colour; re-tinted when the colours change."""
    button.setProperty("themeIcon", name)
    svg, icon = (ASSETS / f"{name}.svg").read_text(), QIcon()
    normal = "on_accent" if button.property("primary") else "text"
    for mode, token in ((QIcon.Normal, normal), (QIcon.Disabled, "disabled")):
        pixmap = QPixmap()
        pixmap.loadFromData(svg.replace("currentColor", _colors[token]).encode(), "SVG")
        icon.addPixmap(pixmap, mode)
    button.setIcon(icon)


def apply(app: QApplication, dark: bool):
    global _colors
    _colors = c = DARK if dark else LIGHT
    palette = QPalette()
    for role, token in ((QPalette.Window, "window"), (QPalette.Base, "surface"), (QPalette.AlternateBase, "panel"),
                        (QPalette.Button, "surface"), (QPalette.ToolTipBase, "surface"), (QPalette.Highlight, "accent"),
                        (QPalette.HighlightedText, "on_accent"), (QPalette.Link, "accent_text"),
                        (QPalette.PlaceholderText, "muted"), (QPalette.Mid, "line"), (QPalette.Dark, "line")):
        palette.setColor(role, QColor(c[token]))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText, QPalette.ToolTipText):
        palette.setColor(role, QColor(c["text"]))
        palette.setColor(QPalette.Disabled, role, QColor(c["disabled"]))
    app.setPalette(palette)
    app.setStyleSheet(QSS.substitute(c, assets=ASSETS.as_posix()))
    for w in app.allWidgets():
        if name := w.property("themeIcon"):
            set_icon(w, name)


def install(app: QApplication):
    """Style the whole app now, and again whenever the system switches between light and dark."""
    system_dark = app.palette().window().color().lightness() < 128  # for desktops that don't report a scheme
    hints = app.styleHints()

    def follow(scheme):
        apply(app, system_dark if scheme == Qt.ColorScheme.Unknown else scheme == Qt.ColorScheme.Dark)

    app.setStyle("Fusion")
    hints.colorSchemeChanged.connect(follow)
    follow(hints.colorScheme())

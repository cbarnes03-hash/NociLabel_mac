"""Noci-Label: the standalone clinician labelling application (no explorer pages, no sidebar).

    python -m vitaldb_explorer.labelling          or          python run_app.py
"""
from __future__ import annotations

import logging
import sys

TITLE = "Noci-Label"
DISCLAIMER = "Research tool for labelling data. Not validated for clinical decision-making."


def _dark_palette(app) -> None:
    from PySide6.QtGui import QColor, QPalette
    from ..gui import monitor as M
    pal = QPalette()
    for role, col in ((QPalette.Window, M.BG0), (QPalette.WindowText, M.TEXT), (QPalette.Base, M.BG0),
                      (QPalette.AlternateBase, M.BG1), (QPalette.Text, M.TEXT), (QPalette.Button, M.BG2),
                      (QPalette.ButtonText, M.TEXT), (QPalette.Highlight, "#0E3447"),
                      (QPalette.HighlightedText, M.TEXT), (QPalette.ToolTipBase, M.BG2),
                      (QPalette.ToolTipText, M.TEXT), (QPalette.PlaceholderText, M.DIM)):
        pal.setColor(role, QColor(col))
    pal.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(M.DIM))
    pal.setColor(QPalette.Disabled, QPalette.Text, QColor(M.DIM))
    app.setPalette(pal)


class LabellerWindow:
    """Factory kept tiny so tests can build the window without exec()."""

    @staticmethod
    def create(source_factory=None):
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QLabel, QMainWindow

        from ..gui import monitor as M
        from ..gui.label_page import LabelPage

        class Window(QMainWindow):
            def __init__(self):
                super().__init__()
                self.setWindowTitle(TITLE)
                self.settings = QSettings("NociLabel", "Labeller")
                try:
                    M.set_scale(float(self.settings.value("text_scale", 1.0)))
                except (TypeError, ValueError):
                    M.set_scale(1.0)
                self.page = LabelPage(source_factory=source_factory)
                self.page.apply_scale()
                self.page.scale_changed.connect(lambda s: self.settings.setValue("text_scale", s))
                self.setCentralWidget(self.page)
                note = QLabel(DISCLAIMER)
                note.setStyleSheet(f"color:{M.MUTED}; padding:2px 10px; font-size:{M.px(12)}px;")
                self.statusBar().addWidget(note)
                self.statusBar().setStyleSheet(f"background:{M.BG0}; border-top:1px solid {M.LINE};")
                self.statusBar().setSizeGripEnabled(False)
                self.resize(1360, 860)
                self.setMinimumSize(980, 640)

            def closeEvent(self, ev):
                if self.page.store is not None:
                    self.page.store.close()
                super().closeEvent(ev)

        return Window()


def create_window(source_factory=None):
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName(TITLE)
    app.setStyle("Fusion")
    _dark_palette(app)
    app.setFont(QFont("Segoe UI" if sys.platform.startswith("win") else "Noto Sans", 11))
    return app, LabellerWindow.create(source_factory)


def main() -> int:
    from .. import config
    try:
        logging.basicConfig(filename=str(config.data_dir() / "labeller.log"), level=logging.INFO)
    except OSError:
        logging.basicConfig(level=logging.INFO)
    try:
        app, win = create_window()
    except Exception as exc:  # pragma: no cover
        logging.getLogger("labeller").exception("Startup failure")
        print(f"The application could not start: {exc}", file=sys.stderr)
        return 1
    win.showMaximized()
    return app.exec()

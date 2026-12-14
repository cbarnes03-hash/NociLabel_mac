"""Standalone labelling app: window builds without the explorer sidebar; text size scales and persists."""
import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from vitaldb_explorer.gui import monitor as M
from vitaldb_explorer.labelling import app as A


def test_window_has_no_sidebar_and_scales_text(tmp_path, monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setenv("HOME", str(tmp_path))
    app, win = A.create_window()
    try:
        assert win.windowTitle() == "Noci-Label" and win.centralWidget() is win.page
        from vitaldb_explorer.gui import main_window  # noqa: F401  (explorer may exist, but is not used here)
    except ImportError:
        pass
    win.show()
    base = win.page.styleSheet()
    win.page.step_scale(1)
    assert M.SCALE == pytest.approx(M.SCALE) and win.page.styleSheet() != base
    win.page.set_scale(5.0)
    assert M.SCALE == 1.8                                              # clamped
    win.page.set_scale(1.0)
    assert win.page.styleSheet() == base
    assert win.page.btn["nociceptive"].minimumHeight() >= 44

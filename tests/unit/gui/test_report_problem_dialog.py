"""Report a problem: the user reviews the text, and the browser opens only on confirm (LL-48)."""

from __future__ import annotations

import types
from urllib.parse import parse_qs, urlsplit

import pytest
from PySide6.QtWidgets import QApplication, QMainWindow

from glider import problem_report
from glider.gui.dialogs import report_problem_dialog
from glider.gui.dialogs.report_problem_dialog import ReportProblemDialog, show_report_problem


def _body_of(url: str) -> str:
    return parse_qs(urlsplit(url).query)["body"][0]


@pytest.fixture
def opened():
    return []


def test_nothing_opens_until_the_user_confirms(qtbot, opened):
    dialog = ReportProblemDialog(
        "Title", "the report", open_url=lambda url: opened.append(url) or True
    )
    qtbot.addWidget(dialog)
    dialog.show()
    assert opened == []

    dialog.body_edit.setPlainText("the report, with my path removed")
    dialog.open_button.click()

    assert len(opened) == 1
    assert _body_of(opened[0]) == "the report, with my path removed"
    assert parse_qs(urlsplit(opened[0]).query)["title"] == ["Title"]
    assert not dialog.isVisible()


def test_cancel_opens_nothing(qtbot, opened):
    dialog = ReportProblemDialog("t", "b", open_url=lambda url: opened.append(url) or True)
    qtbot.addWidget(dialog)
    dialog.show()
    dialog.reject()
    assert opened == []


def test_no_browser_copies_the_link_instead(qtbot):
    dialog = ReportProblemDialog("t", "b", open_url=lambda url: False)
    qtbot.addWidget(dialog)
    dialog.show()
    dialog.open_button.click()
    assert dialog.isVisible()  # stays up so the message can be read
    assert QApplication.clipboard().text() == dialog.url()
    assert "clipboard" in dialog.status_label.text()


def test_show_report_problem_prefills_doctor_and_log(qtbot, monkeypatch, opened):
    monkeypatch.setattr(problem_report, "doctor_output", lambda: "DOCTOR REPORT")
    monkeypatch.setattr("glider.log_files.tail", lambda lines=50: "LAST LOG LINE")
    dialog = show_report_problem(
        summary="ValueError: bad", title="Unexpected error", open_url=opened.append
    )
    qtbot.addWidget(dialog)
    text = dialog.body_edit.toPlainText()
    assert "DOCTOR REPORT" in text and "LAST LOG LINE" in text and "ValueError: bad" in text
    assert dialog.title_edit.text() == "Unexpected error"
    assert opened == []


def test_show_logs_opens_the_log_folder(qtbot, monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr("glider.log_files.log_dir", lambda: tmp_path / "logs")
    monkeypatch.setattr(
        report_problem_dialog.QDesktopServices, "openUrl", lambda url: seen.append(url) or True
    )
    assert report_problem_dialog.open_log_folder()
    assert seen[0].toLocalFile().rstrip("/") == (tmp_path / "logs").as_posix()
    assert (tmp_path / "logs").is_dir()


def _menu_only_window():
    from glider.gui.main_window import MainWindow

    win = MainWindow.__new__(MainWindow)
    QMainWindow.__init__(win)
    win._view_manager = types.SimpleNamespace(is_runner_mode=False)
    win._setup_menu()
    return win


def test_help_menu_has_report_a_problem_and_show_logs(qtbot):
    win = _menu_only_window()
    try:
        help_menu = next(m for m in win.menus() if m.title().replace("&", "") == "Help")
        labels = [a.text().replace("&", "") for a in help_menu.actions()]
        assert "Report a Problem…" in labels
        assert "Show Logs" in labels
    finally:
        win.deleteLater()


def test_the_crash_notice_offers_the_same_report_flow(qtbot, monkeypatch):
    """LL-42/48: the notice is non-modal, stops nothing, and its button opens the review."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QMessageBox

    from glider.gui.main_window import MainWindow

    reports = []
    monkeypatch.setattr(MainWindow, "_on_report_problem", lambda self, s=None: reports.append(s))
    win = _menu_only_window()
    try:
        win.show_unexpected_error_notice("Unexpected error", "body", summary="KeyError: 'x'")
        qtbot.waitUntil(lambda: getattr(win, "_error_notice_box", None) is not None, timeout=2000)
        box = win._error_notice_box
        assert box.windowModality() == Qt.WindowModality.NonModal
        labels = [b.text() for b in box.buttons()]
        assert "Report a problem…" in labels and "Show logs" in labels
        next(b for b in box.buttons() if b.text() == "Report a problem…").click()
        assert reports == ["KeyError: 'x'"]
        assert isinstance(box, QMessageBox)
    finally:
        win.deleteLater()


def test_the_runner_gets_the_notice_bar_not_a_dialog(qtbot, monkeypatch):
    from glider.gui.main_window import MainWindow

    calls = []
    monkeypatch.setattr(
        MainWindow, "_notify_user", lambda self, t, m, level="warning": calls.append((t, level))
    )
    win = _menu_only_window()
    try:
        win._view_manager = types.SimpleNamespace(is_runner_mode=True)
        win.show_unexpected_error_notice("Unexpected error", "body")
        assert calls == [("Unexpected error", "warning")]
    finally:
        win.deleteLater()

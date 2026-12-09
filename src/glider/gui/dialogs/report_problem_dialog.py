"""Help -> Report a problem: review the pre-filled issue, then open it on GitHub (LL-48).

The text carries the end of this launch's log, which can name files, folders
and the computer's user name. So it is shown, editable, before anything leaves
the machine, and the browser opens only on "Open on GitHub". GitHub then shows
the issue once more before it is filed; nothing is ever posted from here.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from glider import log_files, problem_report

logger = logging.getLogger(__name__)


def open_url_in_browser(url: str) -> bool:
    # fromEncoded: the URL is already percent-encoded; QUrl(url) would decode
    # and re-encode it, and not always to the same thing.
    return QDesktopServices.openUrl(QUrl.fromEncoded(url.encode("ascii")))


def open_log_folder() -> bool:
    """Open the log folder in the file manager (Help -> Show logs)."""
    folder = log_files.log_dir()
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError:
        logger.warning("Could not create the log folder %s", folder, exc_info=True)
    return QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))


class ReportProblemDialog(QDialog):
    """The review step. ``url()`` is what "Open on GitHub" would open."""

    def __init__(
        self,
        title: str,
        body: str,
        parent: QWidget | None = None,
        *,
        open_url: Callable[[str], bool] = open_url_in_browser,
    ) -> None:
        super().__init__(parent)
        self._open_url = open_url
        self.setWindowTitle("Report a problem")
        self.resize(720, 560)

        layout = QVBoxLayout(self)
        intro = QLabel(
            "This opens a new issue on GitHub with the text below filled in. "
            "<b>Read it first</b>: the log can name your files, folders and user "
            "name; edit or delete anything you would rather not share. Nothing "
            "is sent until you press <i>Submit</i> on GitHub."
        )
        intro.setWordWrap(True)
        intro.setTextFormat(Qt.TextFormat.RichText)
        layout.addWidget(intro)

        layout.addWidget(QLabel("Title"))
        self.title_edit = QLineEdit(title)
        self.title_edit.setPlaceholderText("A short summary of the problem")
        layout.addWidget(self.title_edit)

        layout.addWidget(QLabel("Details"))
        self.body_edit = QPlainTextEdit(body)
        self.body_edit.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        layout.addWidget(self.body_edit, 1)

        current = log_files.current_log_file()
        where = str(current) if current is not None else str(log_files.log_dir())
        log_label = QLabel(
            f"Full log: {where}<br>Attach it to the issue if the last lines are not enough."
        )
        log_label.setWordWrap(True)
        log_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(log_label)

        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        self.status_label.hide()
        layout.addWidget(self.status_label)

        buttons = QDialogButtonBox()
        self.open_button = buttons.addButton(
            "Open on GitHub", QDialogButtonBox.ButtonRole.AcceptRole
        )
        self.logs_button = QPushButton("Show logs")
        buttons.addButton(self.logs_button, QDialogButtonBox.ButtonRole.ActionRole)
        buttons.addButton(QDialogButtonBox.StandardButton.Cancel)
        self.open_button.clicked.connect(self._on_open)
        self.logs_button.clicked.connect(open_log_folder)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def url(self) -> str:
        return problem_report.issue_url(
            self.title_edit.text().strip(), self.body_edit.toPlainText()
        )

    def _on_open(self) -> None:
        url = self.url()
        if not self._open_url(url):
            logger.warning("Could not open the browser for the problem report")
            QApplication.clipboard().setText(url)
            self.status_label.setText(
                "GLIDER could not open a browser. The link has been copied to the "
                "clipboard; paste it into a browser to open the issue."
            )
            self.status_label.show()
            return
        self.accept()


def show_report_problem(
    parent: QWidget | None = None,
    *,
    summary: str | None = None,
    title: str = "",
    open_url: Callable[[str], bool] = open_url_in_browser,
) -> ReportProblemDialog:
    """Build the report (doctor + log tail) and show the review dialog, non-modal."""
    QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
    try:
        body = problem_report.build_body(summary=summary, title=title)
    finally:
        QApplication.restoreOverrideCursor()
    dialog = ReportProblemDialog(title, body, parent, open_url=open_url)
    dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    dialog.show()
    dialog.raise_()
    return dialog


__all__ = [
    "ReportProblemDialog",
    "open_log_folder",
    "open_url_in_browser",
    "show_report_problem",
]

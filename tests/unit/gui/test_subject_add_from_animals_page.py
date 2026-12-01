"""Adding a subject from the Experiment tab's Animals page (LL-59).

The Subject dialog's OK saved the subject, then refreshed only the
Experiment > Settings dialog -- never the Animals page it was opened from. So
the subject was in the session but the table on screen stayed empty, which
reads as "creating subjects just doesn't work".
"""

from __future__ import annotations

from PySide6.QtWidgets import QDialog

from glider.core.experiment_session import Subject


class _AcceptingSubjectDialog:
    """Stands in for SubjectDialog: OK pressed with ``subject`` typed in."""

    subject = Subject(subject_id="M001", name="Mouse 1", group="Control")

    def __init__(self, *args, **kwargs):
        pass

    def exec(self):
        return QDialog.DialogCode.Accepted

    def get_subject(self):
        return self.subject


def test_a_subject_added_on_the_animals_page_appears_there(
    qtbot, main_window_factory, monkeypatch
):
    import glider.gui.main_window as mw

    window = main_window_factory(desktop_mode=True)
    window._experiment_detail_pages()  # the Animals page, as the tab builds it
    details = window._experiment_details
    assert details._subject_table.rowCount() == 0

    monkeypatch.setattr(mw, "SubjectDialog", _AcceptingSubjectDialog)
    details._on_add_subject()  # the Animals page's Add button

    assert details._subject_table.rowCount() == 1
    assert details._subject_table.item(0, 0).text() == "M001"


def test_adding_a_subject_marks_the_experiment_unsaved(qtbot, main_window_factory, monkeypatch):
    """Through the session, so the window's unsaved marker hears about it."""
    import glider.gui.main_window as mw

    window = main_window_factory(desktop_mode=True)
    window._experiment_detail_pages()
    window.setWindowModified(False)
    monkeypatch.setattr(mw, "SubjectDialog", _AcceptingSubjectDialog)

    window._experiment_details._on_add_subject()

    qtbot.waitUntil(window.isWindowModified, timeout=1000)

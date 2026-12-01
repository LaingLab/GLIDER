"""
Experiment Dialog - Manage experiment metadata and subjects.

Provides a dialog for configuring experiment information
and managing subjects/animals for recording sessions.
"""

import logging
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from glider.core.experiment_types import EXPERIMENT_TYPES, type_label
from glider.gui.styles import colors, radius

if TYPE_CHECKING:
    from glider.core.experiment_session import ExperimentSession, Subject

logger = logging.getLogger(__name__)


#: Widest the embedded form is allowed to get on the Experiment tab. Wide
#: enough for a long recording path, narrow enough that the eye does not have
#: to travel the width of a 27-inch display from a label to its field.
EMBEDDED_FORM_MAX_WIDTH = 900

#: Qt's ``QWIDGETSIZE_MAX``: what ``setMaximumWidth`` takes to mean "no limit".
_NO_MAX_WIDTH = 16777215


class ExperimentDialog(QDialog):
    """
    Dialog for managing experiment metadata and subjects.

    Provides:
    - Experiment info editing (name, protocol, experimenter, etc.)
    - Subject table with add/edit/remove functionality
    - Active subject selection for recordings

    Signals:
        metadata_changed: Emitted when any experiment metadata changes
        active_subject_changed: Emitted when the active subject changes
        subject_added: Emitted when a subject is added
        subject_removed: Emitted when a subject is removed
        edit_subject_requested: Emitted when user wants to edit a subject
    """

    metadata_changed = Signal()
    active_subject_changed = Signal(str)  # subject_id
    subject_added = Signal(object)  # Subject
    subject_removed = Signal(str)  # subject_id
    edit_subject_requested = Signal(str)  # subject_id
    recording_directory_changed = Signal(str)  # directory path

    def __init__(
        self,
        session: "ExperimentSession",
        parent: QWidget | None = None,
        is_touch_mode: bool = False,
    ):
        super().__init__(parent)
        self._session = session
        self._is_touch_mode = is_touch_mode
        self._updating = False  # Prevent recursive updates

        self._setup_ui()
        self._load_from_session()
        self._connect_signals()

    def _setup_ui(self) -> None:
        """Set up the dialog UI."""
        self.setWindowTitle("Experiment Settings")
        self.setMinimumSize(550, 500)
        self.resize(600, 600)

        # Main layout
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(12)

        # Scroll area for content
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll_area.setFrameShape(QFrame.Shape.NoFrame)

        content_widget = QWidget()
        layout = QVBoxLayout(content_widget)
        layout.setContentsMargins(0, 0, 8, 0)
        layout.setSpacing(12)

        # Experiment Info group
        self._info_group = QGroupBox("Experiment Info")
        info_layout = QFormLayout(self._info_group)
        self._info_layout = info_layout
        info_layout.setSpacing(8)
        info_layout.setContentsMargins(12, 20, 12, 12)

        if self._is_touch_mode:
            info_layout.setSpacing(12)

        # Name
        self._name_edit = QLineEdit()
        self._name_edit.setPlaceholderText("Experiment name")
        info_layout.addRow("Name:", self._name_edit)

        # Protocol: the shared ``experiment_type`` (core/experiment_types.py).
        # The older free-text ``metadata.protocol`` is kept in the file but
        # no longer edited here.
        self._protocol_combo = QComboBox()
        self._protocol_combo.setEditable(True)
        self._protocol_combo.addItems([type_label(t) for t in EXPERIMENT_TYPES])
        # Sized to its longest type name by default, which pushed the Pi's
        # 480 px page sideways; the form row still stretches it to fit.
        self._protocol_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._protocol_combo.setMinimumContentsLength(12)
        info_layout.addRow("Protocol:", self._protocol_combo)

        # Experimenter
        self._experimenter_edit = QLineEdit()
        self._experimenter_edit.setPlaceholderText("Experimenter name")
        info_layout.addRow("Experimenter:", self._experimenter_edit)

        # Lab
        self._lab_edit = QLineEdit()
        self._lab_edit.setPlaceholderText("Lab name")
        info_layout.addRow("Lab:", self._lab_edit)

        # Project
        self._project_edit = QLineEdit()
        self._project_edit.setPlaceholderText("Project name")
        info_layout.addRow("Project:", self._project_edit)

        # Notes
        self._notes_edit = QTextEdit()
        self._notes_edit.setMaximumHeight(80)
        self._notes_edit.setPlaceholderText("Experiment notes...")
        info_layout.addRow("Notes:", self._notes_edit)

        # Save Directory
        save_dir_layout = QHBoxLayout()
        self._save_dir_edit = QLineEdit()
        self._save_dir_edit.setReadOnly(True)
        self._save_dir_edit.setPlaceholderText("Default (GLIDER folder in Documents)")
        save_dir_layout.addWidget(self._save_dir_edit)
        self._browse_dir_btn = QPushButton("Browse")
        self._browse_dir_btn.setFixedWidth(80)
        save_dir_layout.addWidget(self._browse_dir_btn)
        info_layout.addRow("Save Dir:", save_dir_layout)

        layout.addWidget(self._info_group)

        # Subjects group
        self._subjects_group = QGroupBox("Subjects")
        subjects_layout = QVBoxLayout(self._subjects_group)
        self._subjects_layout = subjects_layout
        subjects_layout.setSpacing(8)
        subjects_layout.setContentsMargins(12, 20, 12, 12)

        # Subject table
        self._subject_table = QTableWidget()
        self._subject_table.setColumnCount(5)
        self._subject_table.setHorizontalHeaderLabels(["ID", "Name", "Group", "Sex", "Solution"])
        self._subject_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.ResizeToContents
        )
        self._subject_table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.Stretch
        )
        self._subject_table.horizontalHeader().setSectionResizeMode(
            2, QHeaderView.ResizeMode.ResizeToContents
        )
        self._subject_table.horizontalHeader().setSectionResizeMode(
            3, QHeaderView.ResizeMode.ResizeToContents
        )
        self._subject_table.horizontalHeader().setSectionResizeMode(
            4, QHeaderView.ResizeMode.ResizeToContents
        )
        self._subject_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._subject_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._subject_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._subject_table.setMinimumHeight(150)
        self._subject_table.verticalHeader().setVisible(False)
        subjects_layout.addWidget(self._subject_table)

        # Subject buttons
        btn_layout = QHBoxLayout()
        self._subject_buttons = btn_layout
        btn_layout.setSpacing(6)

        self._add_btn = QPushButton("Add")
        self._add_btn.setFixedWidth(70)
        btn_layout.addWidget(self._add_btn)

        self._edit_btn = QPushButton("Edit")
        self._edit_btn.setFixedWidth(70)
        self._edit_btn.setEnabled(False)
        btn_layout.addWidget(self._edit_btn)

        self._remove_btn = QPushButton("Remove")
        self._remove_btn.setFixedWidth(80)
        self._remove_btn.setEnabled(False)
        btn_layout.addWidget(self._remove_btn)

        btn_layout.addStretch()

        self._set_active_btn = QPushButton("Set Active")
        self._set_active_btn.setEnabled(False)
        btn_layout.addWidget(self._set_active_btn)

        subjects_layout.addLayout(btn_layout)

        # Active subject display
        self._active_frame = QFrame()
        self._active_frame.setStyleSheet(f"""
            QFrame {{
                background-color: {colors.with_alpha(colors.SUCCESS, 0.1)};
                border: 1px solid {colors.with_alpha(colors.SUCCESS, 0.3)};
                border-radius: {radius.SMALL}px;
                padding: 4px;
            }}
        """)
        active_layout = QHBoxLayout(self._active_frame)
        active_layout.setContentsMargins(10, 6, 10, 6)

        active_label = QLabel("Active:")
        active_label.setStyleSheet(f"font-weight: bold; color: {colors.SUCCESS};")
        active_layout.addWidget(active_label)

        self._active_subject_label = QLabel("None")
        self._active_subject_label.setStyleSheet(f"color: {colors.SUCCESS};")
        active_layout.addWidget(self._active_subject_label)
        active_layout.addStretch()

        subjects_layout.addWidget(self._active_frame)

        layout.addWidget(self._subjects_group)
        layout.addStretch()

        scroll_area.setWidget(content_widget)
        main_layout.addWidget(scroll_area)

        # Dialog buttons. Held on the instance because :meth:`embed` hides
        # them: on the Experiment tab there is nothing to close.
        button_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        button_box.rejected.connect(self.accept)
        self._button_box = button_box

        if self._is_touch_mode:
            for button in button_box.buttons():
                button.setMinimumHeight(44)

        main_layout.addWidget(button_box)

    def detach_sections(self, *, compact: bool = False) -> tuple[QWidget, QWidget]:
        """Take the two halves out and hand each back as its own page.

        Returns ``(metadata, subjects)`` -- the experiment-info form and the
        subject table, each lifted out of this dialog and wrapped in a scroll
        area of its own, ready to be a section of the Experiment tab.

        **Both halves stay wired to this instance**, which the caller must keep
        alive: every signal, every edit handler and ``set_session`` still
        belong to the dialog, and only its two group boxes have moved. That is
        the point -- the alternative was two new widgets reimplementing a form
        and a table that already work.

        ``compact`` is the Pi's 480px screen; see :meth:`_fit_480`.

        **Call this at most once per instance, and never on one you also mean
        to** ``exec()``. It empties the dialog: what is left is a window with a
        scroll area containing nothing.
        """
        self.setWindowFlags(Qt.WindowType.Widget)
        # The empty shell is left behind as a child of the Experiment page, and
        # a child that was never explicitly hidden is shown whenever its parent
        # next is. Reparenting hides it only if the parent is visible at that
        # moment, and in runner mode the page is not yet: the shell then came
        # up as a 600px blank panel over both sections.
        self.hide()
        self._button_box.hide()

        # The macOS style defaults QFormLayout to FieldsStayAtSizeHint and
        # right-aligned labels. In a 600px dialog that reads fine; on the
        # Experiment tab, which is as wide as the window, it strands the labels
        # in the middle of the page with 200px fields beside them. Set both
        # explicitly so the form looks the same on every platform.
        self._info_layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self._info_layout.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)

        # A ceiling on the form only. "Grows to fill" on a 27-inch display is a
        # 2000px box for a protocol id, so the form stays a readable column --
        # but the subject table is a table, and a table wants the width.
        self._info_group.setMaximumWidth(EMBEDDED_FORM_MAX_WIDTH)

        if compact:
            self._fit_480()

        return self._as_page(self._info_group), self._as_page(self._subjects_group)

    def _fit_480(self) -> None:
        """Make the two pages fit a 480px screen at touch size.

        The buttons' fixed widths were picked for the desktop font, and at
        touch padding "Browse" and "Remove" are clipped, so they size to their
        labels instead. Four buttons at that size are wider than the screen,
        so Set Active drops to a row of its own. The form's labels go above
        their fields, so the label column never takes width from a field
        whatever the platform's font makes of "Experimenter:".
        """
        self._info_layout.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        for button in (self._browse_dir_btn, self._add_btn, self._edit_btn, self._remove_btn):
            button.setMinimumWidth(0)
            button.setMaximumWidth(_NO_MAX_WIDTH)
        self._subject_buttons.removeWidget(self._set_active_btn)
        self._subjects_layout.insertWidget(2, self._set_active_btn)  # under the button row

    @staticmethod
    def _as_page(group: QWidget) -> QWidget:
        """One group box, reparented into a scroll area that fills a section.

        The scroll area is not optional: the subject table and the six-field
        form both outgrow a short window, and a section that clips has no way
        to reach what it clipped.
        """
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        scroll = QScrollArea(page)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        layout.addWidget(scroll)

        host = QWidget()
        host_layout = QVBoxLayout(host)
        host_layout.setContentsMargins(16, 16, 16, 16)
        host_layout.addWidget(group)
        host_layout.addStretch(1)
        scroll.setWidget(host)
        return page

    def _connect_signals(self) -> None:
        """Connect internal signals."""
        # Experiment info changes. Each widget writes only its own field: the
        # Experiment tab and Experiment > Settings are two forms on one
        # session, and only a type change refreshes the other, so a form that
        # wrote every widget back would undo the other form's edits.
        self._name_edit.textChanged.connect(lambda: self._on_info_changed("name"))
        self._protocol_combo.currentTextChanged.connect(
            lambda: self._on_info_changed("experiment_type")
        )
        self._experimenter_edit.textChanged.connect(lambda: self._on_info_changed("experimenter"))
        self._lab_edit.textChanged.connect(lambda: self._on_info_changed("lab"))
        self._project_edit.textChanged.connect(lambda: self._on_info_changed("project"))
        self._notes_edit.textChanged.connect(lambda: self._on_info_changed("notes"))

        # Save directory
        self._browse_dir_btn.clicked.connect(self._on_browse_directory)

        # Subject table
        self._subject_table.itemSelectionChanged.connect(self._on_selection_changed)
        self._subject_table.doubleClicked.connect(self._on_edit_subject)

        # Buttons
        self._add_btn.clicked.connect(self._on_add_subject)
        self._edit_btn.clicked.connect(self._on_edit_subject)
        self._remove_btn.clicked.connect(self._on_remove_subject)
        self._set_active_btn.clicked.connect(self._on_set_active)

    def _load_from_session(self) -> None:
        """Load data from the session metadata."""
        self._updating = True
        try:
            metadata = self._session.metadata

            self._name_edit.setText(metadata.name)

            shown = type_label(metadata.experiment_type)
            idx = self._protocol_combo.findText(shown)
            if idx >= 0:
                self._protocol_combo.setCurrentIndex(idx)
            else:
                self._protocol_combo.setCurrentText(shown)

            self._experimenter_edit.setText(metadata.experimenter)
            self._lab_edit.setText(metadata.lab)
            self._project_edit.setText(metadata.project)
            self._notes_edit.setPlainText(metadata.notes)
            self._save_dir_edit.setText(metadata.recording_directory)

            self._refresh_subject_table()
            self._update_active_display()
        finally:
            self._updating = False

    def _refresh_subject_table(self) -> None:
        """Refresh the subject table from session data."""
        metadata = self._session.metadata
        self._subject_table.setRowCount(len(metadata.subjects))

        for row, subject in enumerate(metadata.subjects):
            # Store subject ID in first column
            id_item = QTableWidgetItem(subject.subject_id)
            id_item.setData(Qt.ItemDataRole.UserRole, subject.id)

            self._subject_table.setItem(row, 0, id_item)
            self._subject_table.setItem(row, 1, QTableWidgetItem(subject.name))
            self._subject_table.setItem(row, 2, QTableWidgetItem(subject.group))
            self._subject_table.setItem(row, 3, QTableWidgetItem(subject.sex))
            self._subject_table.setItem(row, 4, QTableWidgetItem(subject.solution))

            # Highlight active row
            if subject.id == metadata.active_subject_id:
                for col in range(5):
                    item = self._subject_table.item(row, col)
                    if item:
                        item.setBackground(Qt.GlobalColor.darkGreen)

    def _update_active_display(self) -> None:
        """Update the active subject display."""
        subject = self._session.metadata.get_active_subject()
        if subject:
            text = f"{subject.subject_id}"
            if subject.name:
                text += f" - {subject.name}"
            if subject.group:
                text += f" ({subject.group})"
            self._active_subject_label.setText(text)
        else:
            self._active_subject_label.setText("None")

    def _field_value(self, field: str) -> str:
        """What the form shows for one metadata *field*, as it is stored."""
        if field == "experiment_type":
            protocol = self._protocol_combo.currentText().strip()
            # "None" is the no-protocol row's label, never a protocol of its own.
            return "" if protocol.casefold() == "none" else protocol
        if field == "notes":
            return self._notes_edit.toPlainText()
        edits = {
            "name": self._name_edit,
            "experimenter": self._experimenter_edit,
            "lab": self._lab_edit,
            "project": self._project_edit,
        }
        return edits[field].text()

    def _on_info_changed(self, field: str) -> None:
        """Write the one metadata *field* whose widget was edited."""
        if self._updating:
            return

        setattr(self._session.metadata, field, self._field_value(field))

        # Not mark_dirty(): its change signal would refresh every form, this
        # one included, mid-keystroke. The window marks it dirty on
        # metadata_changed, after telling the *other* forms.
        self._session._dirty = True
        self.metadata_changed.emit()

    def _on_browse_directory(self) -> None:
        """Handle browse directory button."""
        directory = QFileDialog.getExistingDirectory(
            self,
            "Select Save Directory",
            self._save_dir_edit.text(),
        )
        if directory:
            self._save_dir_edit.setText(directory)
            self._session.metadata.recording_directory = directory
            self._session.mark_dirty()
            self.recording_directory_changed.emit(directory)

    def _on_selection_changed(self) -> None:
        """Handle subject table selection changes."""
        selected = self._subject_table.selectedItems()
        has_selection = len(selected) > 0

        self._edit_btn.setEnabled(has_selection)
        self._remove_btn.setEnabled(has_selection)
        self._set_active_btn.setEnabled(has_selection)

    def _on_add_subject(self) -> None:
        """Handle add subject button."""
        # Emit signal to let parent open the dialog
        self.edit_subject_requested.emit("")

    def _on_edit_subject(self) -> None:
        """Handle edit subject button or double-click."""
        selected_row = self._subject_table.currentRow()
        if selected_row < 0:
            return

        item = self._subject_table.item(selected_row, 0)
        if item:
            subject_id = item.data(Qt.ItemDataRole.UserRole)
            self.edit_subject_requested.emit(subject_id)

    def _on_remove_subject(self) -> None:
        """Handle remove subject button."""
        selected_row = self._subject_table.currentRow()
        if selected_row < 0:
            return

        item = self._subject_table.item(selected_row, 0)
        if not item:
            return

        subject_id = item.data(Qt.ItemDataRole.UserRole)
        subject = self._session.metadata.get_subject(subject_id)

        if subject:
            reply = QMessageBox.question(
                self,
                "Remove Subject",
                f"Remove subject '{subject.subject_id}'?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply == QMessageBox.StandardButton.Yes:
                self._session.metadata.remove_subject(subject_id)
                self._session.mark_dirty()
                self._refresh_subject_table()
                self._update_active_display()
                self.subject_removed.emit(subject_id)

    def _on_set_active(self) -> None:
        """Handle set active subject button."""
        selected_row = self._subject_table.currentRow()
        if selected_row < 0:
            return

        item = self._subject_table.item(selected_row, 0)
        if item:
            subject_id = item.data(Qt.ItemDataRole.UserRole)
            if self._session.metadata.set_active_subject(subject_id):
                self._session.mark_dirty()
                self._refresh_subject_table()
                self._update_active_display()
                self.active_subject_changed.emit(subject_id)

    def add_subject(self, subject: "Subject") -> None:
        """Add a subject to the session."""
        self._session.metadata.add_subject(subject)
        self._session.mark_dirty()
        self._refresh_subject_table()
        self._update_active_display()
        self.subject_added.emit(subject)

    def update_subject(self, subject: "Subject") -> None:
        """Update an existing subject."""
        # Find and replace the subject
        metadata = self._session.metadata
        for i, s in enumerate(metadata.subjects):
            if s.id == subject.id:
                metadata.subjects[i] = subject
                self._session.mark_dirty()
                self._refresh_subject_table()
                self._update_active_display()
                return

    def refresh(self) -> None:
        """Refresh the dialog from session data."""
        self._load_from_session()

    def set_session(self, session: "ExperimentSession") -> None:
        """Set a new session."""
        self._session = session
        self._load_from_session()

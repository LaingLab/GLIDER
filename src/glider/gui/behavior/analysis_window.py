"""Session Review: a Resolve-style editor for one recording or a whole cohort.

Sessions down the left (the media pool), the video in the middle, what the
selected range contains on the right, and the timeline full width below:
behavior and hardware as tracks under one playhead. Selecting a range *is* the
analysis -- the inspector fills as soon as the drag ends.

Everything computed lives in Qt-free modules
(:mod:`glider.analysis.behavior.session_view`, :mod:`glider.analysis.timeline`,
:mod:`glider.analysis.cohort`), and the widgets in :mod:`glider.gui.review` only
draw. This module wires them together.
"""

from __future__ import annotations

import hashlib
import logging
import math
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPoint, QSettings, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFontMetrics, QIcon, QKeySequence, QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from glider.analysis import markers as mk
from glider.analysis.behavior.retrieval_session import (
    SessionRetrieval,
    litter_row,
    nest_distance_frame,
    nose_to_pup_px,
    pup_rows,
    range_values,
    score_session,
)
from glider.analysis.behavior.retrieval_setup import (
    PROTOCOL_FILE,
    RetrievalProtocol,
    RetrievalSetup,
    SidecarError,
    load_protocol,
    load_setup,
    save_protocol,
    save_setup,
    setup_path,
)
from glider.analysis.behavior.session_view import SessionView, SessionViewError, is_video
from glider.analysis.cohort import (
    discover_sessions,
    recording_candidates,
    recording_filmed,
    session_id_for,
)
from glider.analysis.epochs import (
    CURRENT,
    Epoch,
    metric_catalog,
    metric_sheets,
    threshold_text,
    tidy_frame,
    time_bins,
    wide_frame,
)
from glider.analysis.frame_rate import ASSUMED_FPS
from glider.analysis.timeline import (
    build_timeline,
    describe_summary,
    describe_value,
    hardware_in_range,
    is_binary,
    lane_role,
)
from glider.core.error_text import WRITE_NEXT_STEP, describe_failure
from glider.core.experiment_types import (
    ANALYSIS_PUP_RETRIEVAL,
    EXPERIMENT_TYPES,
    has_analysis,
    type_label,
)
from glider.gui.review.epoch_table import EpochSession, EpochTable
from glider.gui.review.inspector import Inspector, MarkerRow
from glider.gui.review.marker_editor import COHORT_NEEDS_A_FOLDER, MarkerEditor
from glider.gui.review.pool import PoolEntry, SessionPool, ethogram_strip
from glider.gui.review.timeline import (
    TOP_H,
    RetrievalLanes,
    TimelinePanel,
    behavior_order,
    behavior_qcolor,
    lane_color,
    swatch,
)
from glider.gui.review.viewer import TRAIL_DEFAULT_S, KeypointCanvas, Transport
from glider.gui.review.viewport import format_seconds, format_timecode
from glider.gui.styles import colors
from glider.gui.widgets.pastel_glyphs import lucide_icon
from glider.gui.widgets.tool_ui import (
    StatusPill,
    apply_tool_theme,
    caption,
    data_font,
    set_button_role,
    set_text_role,
)

logger = logging.getLogger(__name__)


class _DropTarget(QWidget):
    """Takes dropped files and folders, and says which."""

    dropped = Signal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event):  # noqa: N802 - Qt override
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):  # noqa: N802 - Qt override
        paths = [Path(u.toLocalFile()) for u in event.mimeData().urls() if u.toLocalFile()]
        if paths:
            event.acceptProposedAction()
            self.dropped.emit(paths)


class _ClickablePill(StatusPill):
    """A pill that does something when clicked (only while it is marked clickable)."""

    clicked = Signal()

    def set_clickable(self, on: bool, tip: str | None = None) -> None:
        """*tip* replaces the tooltip; None leaves whatever was set."""
        self._clickable = on
        self.setCursor(Qt.CursorShape.PointingHandCursor if on else Qt.CursorShape.ArrowCursor)
        if tip is not None:
            self.setToolTip(tip)

    def mouseReleaseEvent(self, event):  # noqa: N802 - Qt override
        super().mouseReleaseEvent(event)
        if getattr(self, "_clickable", False) and event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()


class _ElidedLabel(QLabel):
    """A label that shortens its text with '…' to fit, instead of clipping mid-word."""

    def __init__(self, text: str = "") -> None:
        super().__init__()
        self._full = text
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._elide()

    def setText(self, text: str) -> None:  # noqa: N802
        self._full = text
        self._elide()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._elide()

    def _elide(self) -> None:
        shown = QFontMetrics(self.font()).elidedText(
            self._full, Qt.TextElideMode.ElideLeft, max(self.width(), 1)
        )
        super().setText(shown)


def _settings() -> QSettings:
    """Where the window keeps its layout. Tests point this at a temp file."""
    return QSettings()


def _short_path(path: Path, keep: int = 3) -> str:
    """The tail of a path, enough to recognize a session without filling the row.

    Apply-run outputs are nested several folders deep under a share, and the
    last few components (cohort / session / file) are what tells one animal
    from another. The full path stays on the tooltip.
    """
    parts = Path(path).parts
    return str(path) if len(parts) <= keep else "…/" + "/".join(parts[-keep:])


#: Exported tables carry a byte-order mark: without one Excel reads UTF-8 as
#: Windows-1252, and a range named "Stim–Post" opens as "Stimâ€“Post".
_EXCEL_CSV = "utf-8-sig"


def _write_workbook(path: Path, sheets: dict) -> None:
    """One sheet per table, in order, with the header row frozen."""
    import openpyxl  # noqa: F401  # ImportError here, not deep inside pandas
    import pandas as pd

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, table in sheets.items():
            table.to_excel(writer, sheet_name=name, index=False, freeze_panes=(1, 0))


def _unique(ids: list[str]) -> list[str]:
    """Session ids made unique, later repeats suffixed `` (2)``, `` (3)``.

    An id is a folder or video stem, so ``run_a/m01`` and ``run_b/m01`` share
    one; the epoch table and its wide export key rows on it.
    """
    seen: Counter = Counter()
    out = []
    for sid in ids:
        seen[sid] += 1
        out.append(sid if seen[sid] == 1 else f"{sid} ({seen[sid]})")
    return out


def _measure_item(text: str) -> QTableWidgetItem:
    """A measured value: monospace, right-aligned.

    These columns are read downward to compare animals, and centered
    proportional digits put every decimal point in a different place, so the
    column could not be scanned at all. See the type-roles note in
    :mod:`glider.gui.widgets.tool_ui`.
    """
    item = QTableWidgetItem(text)
    item.setFont(data_font())
    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    return item


def _behavior_item(name: str, order: list[str]) -> QTableWidgetItem:
    """A behavior name carrying the color of its own band on the timeline.

    The color comes from the same :func:`behavior_qcolor` the ethogram bar
    and the annotated video overlay use, so one behavior is one color in the
    timeline, in this table, and in the exported MP4. Without the chip the
    table and the bar directly above it share no visual link at all, and
    finding which stripe a row refers to means reading the labels one by one.
    """
    item = QTableWidgetItem(name)
    chip = QPixmap(10, 10)
    chip.fill(Qt.GlobalColor.transparent)
    painter = QPainter(chip)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(QBrush(behavior_qcolor(name, order)))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(0, 0, 10, 10, 3, 3)
    finally:
        painter.end()
    item.setIcon(QIcon(chip))
    return item


def _recording_or_none(folder: Path):
    """The GLIDER recording in *folder*, or None if there isn't one.

    ``Session.load`` returns an empty session for any readable directory at
    all, so "did it load" answers nothing — "did discovery find an artifact"
    is the question, and an empty frame is how a missing one arrives.
    """
    from glider.analysis import Session

    session = Session.load(folder)
    found = any(not frame.empty for frame in (session.tracking, session.data, session.events))
    return session if found else None


def _dress_table(table: QTableWidget) -> None:
    """Make a results table read as a table rather than a grid in a box.

    The columns used to keep their default 100px width whatever the window
    size, leaving a wide empty strip to the right of the last one and making
    the numbers look like debug output. The first column carries the name and
    takes the slack; the numeric columns size to their content.
    """
    header = table.horizontalHeader()
    header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
    header.setHighlightSections(False)
    # The stretched name column is left-aligned content, so its heading is too.
    heading = table.horizontalHeaderItem(0)
    if heading is not None:
        heading.setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    table.setAlternatingRowColors(True)
    table.setShowGrid(False)
    table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    table.verticalHeader().setDefaultSectionSize(28)


# Everything a lab's files can make loading raise. One escaping a menu action
# would only reach the generic unexpected-error notice (gui/error_notice.py)
# instead of a message that names the file. (SessionViewError is a ValueError;
# it is named for the reader.)
_UNREADABLE = (SessionViewError, OSError, ValueError, KeyError)


def _select_all_text() -> str:
    """⌘A on macOS, Ctrl+A elsewhere."""
    return QKeySequence(QKeySequence.StandardKey.SelectAll).toString(
        QKeySequence.SequenceFormat.NativeText
    )


#: Time-bin export: exploration accumulates from the first bin (see
#: ``AnalysisWindow._cumulative_exploration``), so its columns say so.
_CUMULATIVE_KEYS = {
    "cells_entered": "cells_entered_cumulative",
    "explored_percent": "explored_percent_cumulative",
}


def _cumulative_metric(metric):
    if metric.key not in _CUMULATIVE_KEYS:
        return metric
    return replace(metric, key=_CUMULATIVE_KEYS[metric.key], label=f"{metric.label}, cumulative")


def _zero_fill_across_epochs(rows_by_epoch: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """Zero-fill ``<state>_s`` and ``_bouts`` using the states seen in *any* epoch.

    ``range_rows`` already zero-fills a behavior some session showed within
    that one call's own rows (a measurement, not a gap -- see its comment),
    but the epoch table's catalog is the union of states over every epoch. A
    behavior seen only in Stim left every Baseline row without a
    ``<state>_s`` key at all, so the whole Baseline column read "-" where
    0.00 was the true measurement. ``setdefault`` is idempotent, so mutating
    the cached row lists in place is safe.
    """
    states = sorted(
        {s for rows in rows_by_epoch.values() for row in rows for s in row.get("_states", ())}
    )
    for rows in rows_by_epoch.values():
        for row in rows:
            if not row.get("outside"):
                for state in states:
                    row.setdefault(f"{state}_s", 0.0)
                    row.setdefault(f"{state}_bouts", 0)
    return rows_by_epoch


_NO_PUPS = "No pup tracks: run the pup pass in Batch Pose"


@dataclass
class _RetrievalState:
    """One video's retrieval sidecars as read, and what re-scoring can reuse."""

    setup: RetrievalSetup
    protocol: RetrievalProtocol
    # Each False when its file exists but could not be read: it is never
    # overwritten, and the other file stays editable.
    setup_writable: bool = True
    setup_error: str = ""
    protocol_writable: bool = True
    protocol_error: str = ""
    # Nose-to-pup distances: the slow part of scoring, and independent of
    # every setting but the nose keypoint.
    nose_pup_px: np.ndarray | None = None


def _with_scale(setup: RetrievalSetup, view: SessionView) -> RetrievalSetup:
    """The setup as scored: its own scale, else the session's calibration."""
    return replace(setup, px_per_mm=setup.px_per_mm or view.px_per_mm)


def _retrieval_lanes(result: SessionRetrieval, setup: RetrievalSetup) -> RetrievalLanes:
    """A score as the timeline draws it: a lane per pup, the nose -> nest line, the setup.

    Flags are video frames, as the pup lanes are: a pup video paired with its
    recording has a flow-relative ruler, and video seconds drawn on it sat off
    by the time between the first video frame and flow start.
    """
    fps = result.fps
    flags = [(result.t0, "Trial start", colors.NOSE)]
    flags += [
        # The first frame the nest period covers (from_s <= frame / fps).
        (int(math.ceil(p.from_s * fps - 1e-6)), f"Nest {i}", colors.NEST)
        for i, p in enumerate(setup.nests, start=1)
    ]
    if result.end < result.n_frames:
        flags.append((result.end, "Cutoff", colors.ERROR))
    return RetrievalLanes(
        pups=[(name, result.state_codes(k)) for k, name in enumerate(result.pups)],
        retrieved_at={
            name: result.t0 + round(pup.retrieval_latency_s * fps)
            for name, pup in result.pups.items()
            if np.isfinite(pup.retrieval_latency_s)
        },
        distance=result.nose_nest_cm,
        flags=flags,
    )


_EDIT_KEYS = {
    Qt.Key.Key_I,
    Qt.Key.Key_O,
    Qt.Key.Key_X,
    Qt.Key.Key_Z,
    Qt.Key.Key_Escape,
    Qt.Key.Key_J,
    Qt.Key.Key_K,
    Qt.Key.Key_L,
}


class AnalysisWindow(QMainWindow):
    """Scrub a session, select a range, and read what is in it."""

    #: The experiment's type, as the user picked it in the top bar. Setting it
    #: from outside (:meth:`set_experiment_type`) does not announce it.
    experiment_type_chosen = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Session Review")
        self.resize(1440, 900)
        self._view: SessionView | None = None
        # The shown session: an ethogram CSV, or a recording folder.
        self._ethogram_csv: Path | None = None
        self._frame = 0
        self._rate = 1
        self._heatmap_grid: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._cohort: list[tuple[Path, SessionView]] = []
        self._ids: list[str] = []
        # The ids before _unique: what glider_project.json knows them by.
        self._manifest_ids: list[str] = []
        self._groups: list[str] = []
        self._timelines: list = []
        self._recordings_of: list = []
        self._shown = -1
        # Rows per range, keyed on the range and the zones (see range_rows).
        self._cohort_cache: dict[tuple, list[dict]] = {}
        # The current range in seconds: what the user selected, kept as is
        # while other animals are shown (see _show_session).
        self._current_span: tuple[float, float] | None = None
        self._switching = False  # a selection set by a session switch, not the user
        # Recording folder -> its loaded Session (None: nothing GLIDER wrote
        # there). A recording's CSVs are megabytes parsed on the GUI thread.
        self._recordings: dict[Path, object] = {}
        self._zones = None
        # Each session's drawn arena, by cohort index: ``(arena, source)``, or
        # None when the session has none. Looked up once, on first need.
        self._arenas: dict[int, tuple | None] = {}
        self._tour = None
        self._cohort_root: Path | None = None
        # Marker files by the folder they sit in, kept for the cohort's
        # lifetime so markers typed while a write was failing survive a
        # session switch. The cohort file exists only for a folder opened as
        # a cohort.
        self._marker_stores: dict[Path, mk.MarkerStore] = {}
        self._cohort_store: mk.MarkerStore | None = None
        self._editor: MarkerEditor | None = None
        # Pup retrieval, by cohort index and cleared with the cohort: each
        # video's sidecars, and its score or the reason it has none.
        self._retrieval_state: dict[int, _RetrievalState] = {}
        self._retrievals: dict[int, SessionRetrieval | str] = {}
        # (gate, shown session) the retrieval tab and overlay were last synced
        # for; see _apply_experiment_type.
        self._retrieval_synced: tuple[bool, int] | None = None

        central = QWidget()
        central.setObjectName("ToolPage")
        page = QVBoxLayout(central)
        page.setContentsMargins(0, 0, 0, 0)
        page.setSpacing(0)
        page.addWidget(self._build_top_bar())

        self._pool = SessionPool()
        # The tree must not steal J/K/L/arrow-key frame stepping when it has
        # focus after a click -- those keys are the whole point of the window.
        self._pool.tree.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._pool.session_picked.connect(self._on_session_picked)
        self._pool.group_assigned.connect(self.set_groups)
        self._canvas = KeypointCanvas()
        self._transport = Transport()
        viewer = QFrame()
        viewer.setObjectName("ReviewPanel")
        viewer_column = QVBoxLayout(viewer)
        viewer_column.setContentsMargins(0, 0, 0, 0)
        viewer_column.setSpacing(0)
        viewer_column.addWidget(self._canvas, 1)
        viewer_column.addWidget(self._transport)
        self._inspector = Inspector()

        # Panels from plugins (glider.review_panel entry points): each side one
        # is a column between the video and the inspector, each timeline one a
        # tab. All start hidden; the View menu shows them.
        from glider.gui.review.extensions import PanelHost, load_review_panels

        self._panels = PanelHost(load_review_panels())
        # Measures from plugins (glider.range_metrics): extra epoch/bin columns.
        from glider.analysis.behavior.object_distance import ObjectDistanceMetrics
        from glider.analysis.range_extensions import (
            RangeMetricHost,
            load_range_metric_providers,
        )

        # Distance to each tracked object is built in, but rides the same host:
        # its columns then reach the epoch table and every range export alike.
        self._range_metrics = RangeMetricHost(
            [ObjectDistanceMetrics(self._object_point), *load_range_metric_providers()]
        )
        side = [p for p in self._panels.panels if p.placement == "side"]
        self._top_split = QSplitter(Qt.Orientation.Horizontal)
        for widget in [self._pool, viewer, *(p.widget() for p in side), self._inspector]:
            self._top_split.addWidget(widget)
        self._top_split.setCollapsible(1, False)
        self._top_split.setStretchFactor(1, 1)
        self._top_split.setSizes([250, 860, *([420] * len(side)), 330])

        self._timeline_panel = TimelinePanel()
        self._split = QSplitter(Qt.Orientation.Vertical)
        self._split.addWidget(self._top_split)
        self._split.addWidget(self._timeline_panel)
        self._split.setCollapsible(0, False)
        self._split.setCollapsible(1, False)
        self._split.setSizes([520, 380])
        # Nothing open: one card that says what to do (0); the editor once a
        # session loads (1).
        self._empty = self._build_empty_card()
        self._body = QStackedWidget()
        self._body.addWidget(self._empty)
        self._body.addWidget(self._split)
        page.addWidget(self._body, 1)
        self._body.currentChanged.connect(self._on_body_changed)
        self._on_body_changed(0)
        self.setCentralWidget(central)
        self._build_status_bar()

        # The names below are what the rest of this module -- and its tests --
        # reach for. They point into the new panels.
        self._bar = self._timeline_panel.view
        self._tables = self._timeline_panel
        self._bouts = self._inspector.bouts
        self._zone_table = self._inspector.zones
        self._session_text = self._inspector.summary
        # The trail length's holder, never shown: View ▸ Trail length… sets it.
        self._trail_s = QDoubleSpinBox(self)
        self._trail_s.setVisible(False)
        self._trail_s.setRange(0.5, 60.0)
        self._trail_s.setValue(TRAIL_DEFAULT_S)
        transport = self._transport
        self._play, self._clock, self._bout_label = transport.play, transport.clock, transport.bout
        self._video_on = transport.video_on
        self._heatmap_on = transport.heatmap_on
        self._trail_on = transport.trail_on

        self._bar.scrubbed.connect(self._set_frame)
        self._bar.selection_changed.connect(self._on_selection)
        self._bar.selection_cleared.connect(self._on_selection_cleared)
        self._bar.context_menu_requested.connect(self._show_timeline_menu)
        self._bar.hidden_changed.connect(self._remember_hidden)
        self._wire_transport()
        self._build_epoch_table()
        # Plugin tabs go after the window's own, so theirs keep their places.
        for panel in self._panels.panels:
            if panel.placement == "timeline":
                self._timeline_panel.addTab(panel.widget(), panel.title)
        self._build_bout_stepper()
        self._inspector.grid_n.setValue(int(_settings().value(self._GRID_KEY, 3, type=int) or 3))
        self._inspector.grid_n.valueChanged.connect(self._on_grid_changed)
        self._trail_s.valueChanged.connect(self._apply_trail)
        self._bar.marker_clicked.connect(self._go_to_marker)
        self._bar.marker_activated.connect(self._edit_marker)
        self._bar.marker_changed.connect(self._marker_dragged)
        self._inspector.marker_picked.connect(self._go_to_marker)
        self._inspector.save_marker_btn.clicked.connect(self._add_range_marker)
        self._inspector.draw_arena_requested.connect(lambda: self._draw_arena())
        self._timeline_panel.marker_btn.clicked.connect(lambda: self._add_point_marker())
        self._timeline_panel.range_marker_btn.triggered.connect(self._add_range_marker)
        retrieval = self._inspector.retrieval
        retrieval.set_trial_start.connect(self._set_trial_start)
        retrieval.remove_nest.connect(self._remove_nest)
        retrieval.redraw_nest.connect(self._redraw_nest)
        retrieval.set_scale.connect(self._set_scale)
        retrieval.edit_protocol.connect(self._edit_protocol)
        retrieval.jump_to.connect(lambda s: self._set_frame(round(s * self._view.fps)))

        self._restore_layout()
        self._build_view_menu()
        # Opened with parent=None, so nothing hands it the app theme.
        apply_tool_theme(self)
        self._even_out_menus()
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._advance)

    # ------------------------------------------------------------------
    # construction

    def _even_out_menus(self) -> None:
        """Open, Setup, View and Export at one width: the widest's, in this platform's font.

        A fixed min-width in the stylesheet held only while every label fit
        inside it -- true of the macOS font, not of Windows', where three of
        them came out 110, 118 and 130 px. Measured after the theme is
        applied, so the padding that makes room for the arrow is counted.
        """
        buttons = (
            self._open_btn,
            self._setup_btn,
            self._view_btn,
            self._export_menu_btn,
        )
        for button in buttons:
            button.ensurePolished()
        width = max(button.sizeHint().width() for button in buttons)
        for button in buttons:
            button.setMinimumWidth(width)

    def _menu_button(self, text: str, items, *, role: str | None = None):
        button = QPushButton(text)
        # One size and one arrow for every top-bar menu (tools.qss). Left to
        # the role styles, Open was taller than its neighbors and each arrow
        # sat in its button's bottom-right corner.
        button.setObjectName("ReviewMenu")
        if role is not None:
            set_button_role(button, role)
        menu = QMenu(button)
        actions = [menu.addAction(label, slot) for label, slot in items]
        button.setMenu(menu)
        return button, actions

    def set_experiment_type(self, experiment_type: str) -> None:
        """Show *experiment_type* without announcing it (it came from outside)."""
        experiment_type = experiment_type or ""
        combo = self._type_combo
        blocked = combo.blockSignals(True)
        # A custom type (a Run-tab preset's name) gets one extra row. Drop the
        # previous one first so switching between presets does not pile them up.
        while combo.count() > len(EXPERIMENT_TYPES):
            combo.removeItem(combo.count() - 1)
        index = combo.findData(experiment_type)
        if index < 0:
            combo.addItem(type_label(experiment_type), experiment_type)
            index = combo.count() - 1
        combo.setCurrentIndex(index)
        combo.blockSignals(blocked)
        self._experiment_type = experiment_type
        self._apply_experiment_type()

    def _on_type_picked(self, index: int) -> None:
        self._experiment_type = self._type_combo.itemData(index) or ""
        self._apply_experiment_type()
        self.experiment_type_chosen.emit(self._experiment_type)

    def _has_analysis(self, key: str) -> bool:
        """Whether the experiment's preset unlocks the analysis *key* (the one gate)."""
        return has_analysis(self._experiment_type, key)

    def _apply_experiment_type(self) -> None:
        """Show or hide each analysis the experiment's preset unlocks. Later tasks add to this.

        Runs on every keystroke in the Experiment tab's Protocol box, so it does
        nothing unless the gate's answer or the shown session changed since
        the last sync (_adopt syncs each session it shows).
        """
        self._type_menu.setTitle(f"Experiment type: {self._type_combo.currentText()}")
        gate = self._has_analysis(ANALYSIS_PUP_RETRIEVAL)
        if (gate, self._shown) == self._retrieval_synced:
            return
        if gate != bool(self._retrieval_synced and self._retrieval_synced[0]):
            for action in (self._export_retrieval_action, self._export_nest_action):
                action.setVisible(gate)
            # The per-range retrieval numbers come and go with the gate.
            self._invalidate_cohort_cache()
            self._fill_epochs()
        self._sync_retrieval()

    def _build_top_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("ReviewTopBar")
        row = QHBoxLayout(bar)
        row.setContentsMargins(14, 6, 10, 6)
        row.setSpacing(10)
        self._open_btn, _ = self._menu_button(
            "Open",
            [
                ("Open ethogram…", self._open),
                ("Open video…", self._open_video),
                ("Open recording folder…", self._open_recording),
                ("Open folder as cohort…", self._open_folder),
            ],
            role="primary",
        )
        row.addWidget(self._open_btn)
        # The session's name and pills: shown once one is open (_on_body_changed).
        self._session_info = QWidget()
        info = QHBoxLayout(self._session_info)
        info.setContentsMargins(0, 0, 0, 0)
        info.setSpacing(10)
        self._path_label = _ElidedLabel("No session loaded")
        set_text_role(self._path_label, "muted")
        info.addWidget(self._path_label, 1)
        self._session_state = StatusPill("None loaded")
        self._hw_pill = StatusPill("")
        self._hw_pill.setVisible(False)
        self._scale_pill = _ClickablePill("")
        self._scale_pill.setVisible(False)
        # Looked up when clicked, not bound now: the handler stays replaceable.
        self._scale_pill.clicked.connect(lambda: self._set_scale())
        # Shown only when the session records no frame rate and every time on
        # screen is computed at the 30 fps stand-in.
        self._fps_pill = StatusPill("")
        self._fps_pill.setVisible(False)
        for pill in (self._session_state, self._hw_pill, self._scale_pill, self._fps_pill):
            info.addWidget(pill)
        row.addWidget(self._session_info)
        row.addStretch(1)
        self._build_setup_menu()
        # Filled by _build_view_menu once the panels exist.
        self._view_btn, _ = self._menu_button("View", [])
        self._view_btn.setToolTip("Show or hide the window's panels and set the trail")
        self._export_menu_btn, export_actions = self._menu_button(
            "Export",
            [
                ("This range (CSV)…", self._export_window),
                ("Markers (CSV)…", self._export_markers),
                ("Epoch table, tidy (CSV)…", lambda: self._export_epochs("tidy")),
                ("Epoch table, wide (CSV)…", lambda: self._export_epochs("wide")),
                ("Time bins (CSV)…", self._export_bins),
                ("Heatmap (PNG + CSV)…", self._export_heatmap),
                ("Current frame (PNG)…", self._export_frame),
                ("Retrieval tables (CSV)…", self._export_retrieval),
                ("Nest distance per frame (CSV)…", self._export_nest_distance),
                ("Object distance per frame (CSV)…", self._export_object_distance),
            ],
        )
        self._export_window_action = export_actions[0]
        self._export_heatmap_btn = export_actions[5]
        self._export_retrieval_action, self._export_nest_action = export_actions[7:9]
        self._export_menu_btn.menu().insertSeparator(self._export_retrieval_action)
        # Shown under a pup-retrieval preset only (_apply_experiment_type).
        for action in (self._export_retrieval_action, self._export_nest_action):
            action.setVisible(False)
        self._export_window_action.setEnabled(False)
        self._export_heatmap_btn.setEnabled(False)
        self._tour_btn, _ = self._menu_button(
            "?", [("Tutorial", self.start_tour), ("Keyboard shortcuts", self._show_shortcuts)]
        )
        set_button_role(self._tour_btn, "ghost")
        self._tour_btn.setObjectName("ReviewHelp")
        for button in (self._setup_btn, self._view_btn, self._export_menu_btn, self._tour_btn):
            row.addWidget(button)
        return bar

    def _build_setup_menu(self) -> None:
        """Setup: what changes the analysis -- experiment type, arena, zones, scale, fixes."""
        self._setup_btn, _ = self._menu_button("Setup", [])
        menu = self._setup_btn.menu()
        self._experiment_type = ""
        # The type's holder, never shown: set_experiment_type keeps a custom
        # type's row in it, and the menu below is drawn from it on each open.
        self._type_combo = QComboBox(self)
        self._type_combo.setVisible(False)
        for experiment_type in EXPERIMENT_TYPES:
            self._type_combo.addItem(type_label(experiment_type), experiment_type)
        self._type_combo.currentIndexChanged.connect(self._on_type_picked)
        self._type_menu = menu.addMenu("")
        self._type_menu.setToolTipsVisible(True)
        self._type_menu.aboutToShow.connect(self._fill_type_menu)
        self._fill_type_menu()
        arena = menu.addMenu("Arena")
        arena.addAction("Draw arena…", self._draw_arena)
        arena.addAction("Load arena…", self._load_arena)
        zones = menu.addMenu("Zones")
        zones.addAction("Draw zones…", self._draw_zones)
        zones.addAction("Load zones…", self._load_zones)
        zones.addAction("Clear zones", self._clear_zones)
        self._scale_action = menu.addAction("Scale…", lambda: self._set_scale())
        self._scale_action.setEnabled(False)  # a pup video's (_show_scale)
        self._scale_action.setToolTip("Measures a pup video's scale")
        menu.setToolTipsVisible(True)
        menu.addSeparator()
        # Shown only when the session needs them (_adopt).
        self._pick_poses_action = menu.addAction("Choose pose CSV…", self._choose_pose_csv)
        self._fix_resolution_action = menu.addAction(
            "Set arena size from video…", self._resolution_from_video
        )
        for action in (self._pick_poses_action, self._fix_resolution_action):
            action.setVisible(False)

    def _fill_type_menu(self) -> None:
        """The experiment types, from the holder, with the current one checked."""
        menu, combo = self._type_menu, self._type_combo
        menu.setTitle(f"Experiment type: {combo.currentText()}")
        menu.clear()
        for index in range(combo.count()):
            action = menu.addAction(combo.itemText(index))
            action.setCheckable(True)
            action.setChecked(index == combo.currentIndex())
            if has_analysis(combo.itemData(index), ANALYSIS_PUP_RETRIEVAL):
                action.setToolTip("Shows retrieval scoring")
            action.triggered.connect(lambda _=False, i=index: combo.setCurrentIndex(i))

    def _on_body_changed(self, index: int) -> None:
        """The controls that need a session show with the editor, not on the empty card."""
        for widget in (self._session_info, self._setup_btn, self._view_btn, self._export_menu_btn):
            widget.setVisible(index == 1)

    def _build_empty_card(self) -> QWidget:
        page = _DropTarget()
        page.dropped.connect(self._open_dropped)
        card = QFrame()
        card.setObjectName("Card")
        column = QVBoxLayout(card)
        column.setContentsMargins(28, 24, 28, 24)
        column.setSpacing(6)
        title = QLabel("Open a session to review")
        font = title.font()
        font.setPointSize(font.pointSize() + 4)
        title.setFont(font)
        column.addWidget(title)
        hint = QLabel(
            "A recording folder, an ethogram CSV, or a whole cohort folder. Or drop it here."
        )
        set_text_role(hint, "muted")
        column.addWidget(hint)
        column.addSpacing(8)
        buttons = QHBoxLayout()
        # Looked up when clicked, not bound now: the handlers stay replaceable.
        for text, name in (
            ("Open Recording…", "_open_recording"),
            ("Open File…", "_open"),
            ("Open Cohort Folder…", "_open_folder"),
        ):
            button = QPushButton(text)
            button.clicked.connect(lambda _=False, n=name: getattr(self, n)())
            buttons.addWidget(button)
            if name == "_open_recording":
                set_button_role(button, "primary")
        buttons.addStretch(1)
        column.addLayout(buttons)
        outer = QVBoxLayout(page)
        outer.addStretch(1)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(card)
        row.addStretch(1)
        outer.addLayout(row)
        outer.addStretch(2)
        return page

    def _open_dropped(self, paths: list[Path]) -> None:
        if len(paths) == 1:
            self.open_path(paths[0])
        elif paths:
            self.load_many(paths)

    def _build_status_bar(self) -> None:
        bar = self.statusBar()
        bar.setObjectName("ReviewStatus")
        bar.setSizeGripEnabled(False)
        # Transient messages only: the session's path is the top bar's tooltip.

    def _wire_transport(self) -> None:
        t = self._transport
        t.play.clicked.connect(self._toggle_play)
        t.back.clicked.connect(lambda: self._step_frames(-1))
        t.forward.clicked.connect(lambda: self._step_frames(+1))
        t.to_start.clicked.connect(lambda: self._jump(start=True))
        t.to_end.clicked.connect(lambda: self._jump(start=False))
        t.video_on.setEnabled(False)
        t.video_on.setToolTip(
            "Draw the session's video behind the keypoints. Enabled when a "
            "video for this session can be found."
        )
        t.video_on.toggled.connect(self._canvas.set_show_video)
        t.arena_on.toggled.connect(self._canvas.set_show_arena)
        t.poses_on.toggled.connect(self._canvas.set_show_poses)
        t.distances_on.toggled.connect(self._canvas.set_show_distances)
        t.pups_on.setVisible(False)  # shown for a pup session (_publish_retrieval)
        t.pups_on.toggled.connect(self._canvas.set_show_pups)
        t.objects_on.setVisible(False)  # shown for a session with objects (_adopt)
        t.objects_on.toggled.connect(self._canvas.set_show_objects)
        t.object_distance_on.setVisible(False)
        t.object_distance_on.toggled.connect(self._canvas.set_show_object_distance)
        t.object_menu.menuAction().setVisible(False)
        t.object_menu.aboutToShow.connect(lambda: self._object_distance_menu(t.object_menu))
        t.trail_on.toggled.connect(self._apply_trail)
        t.heatmap_on.toggled.connect(self._apply_heatmap)
        t.zones_on.toggled.connect(self._canvas.set_show_zones)
        # Overlays ▾ ▸ Distance pairs / Measured from: rebuilt per opening.
        t.pairs_menu.aboutToShow.connect(lambda: self._pairs_menu(t.pairs_menu))
        t.point_menu.aboutToShow.connect(lambda: self._body_point_menu(t.point_menu))
        t.hud_on.toggled.connect(self._canvas.set_show_hud)

    def _build_epoch_table(self) -> None:
        # One row per animal, a column group per epoch. The cohort is the unit
        # of analysis, and this is the table that gets exported.
        self._epoch = EpochTable()
        self._epoch.session_picked.connect(self._pool.select)
        self._epoch.session_opened.connect(self._open_from_epochs)
        self._epoch.export_requested.connect(self._export_epochs)
        for table in (self._bouts, self._zone_table):
            _dress_table(table)
        self._timeline_panel.addTab(self._epoch, "Epoch table")
        self._timeline_panel.currentChanged.connect(self._on_tab_changed)

    def _build_bout_stepper(self) -> None:
        # Jumping between bouts, which is what reviewing an ethogram actually
        # consists of. (Controls unchanged from the old transport strip.)
        slot = self._timeline_panel.bout_slot
        slot.addWidget(caption("Bouts"))
        self._bout_filter = QComboBox()
        self._bout_filter.setToolTip(
            "Which bouts the [ and ] keys step between. 'Any change' stops at "
            "every boundary; a behavior stops only at the starts of that one."
        )
        self._bout_filter.setMinimumWidth(140)
        slot.addWidget(self._bout_filter)
        self._prev_bout = QPushButton()
        self._prev_bout.setIcon(lucide_icon("chevron-left", colors.TEXT_SECONDARY, 16))
        self._prev_bout.setToolTip("Previous bout  ( [ )")
        self._prev_bout.setMaximumWidth(34)
        set_button_role(self._prev_bout, "icon")
        self._prev_bout.clicked.connect(lambda: self._step_bout(-1))
        self._next_bout = QPushButton()
        self._next_bout.setIcon(lucide_icon("chevron-right", colors.TEXT_SECONDARY, 16))
        self._next_bout.setToolTip("Next bout  ( ] )")
        self._next_bout.setMaximumWidth(34)
        set_button_role(self._next_bout, "icon")
        self._next_bout.clicked.connect(lambda: self._step_bout(+1))
        slot.addWidget(self._prev_bout)
        slot.addWidget(self._next_bout)

    def _restore_layout(self) -> None:
        settings = _settings()
        for key, splitter in (("review/split", self._split), (self._top_key(), self._top_split)):
            state = settings.value(key)
            if state is not None:
                splitter.restoreState(state)

    def _save_layout(self) -> None:
        settings = _settings()
        settings.setValue("review/split", self._split.saveState())
        settings.setValue(self._top_key(), self._top_split.saveState())

    def _top_key(self) -> str:
        """Splitter key per column count, so a plugin panel never inherits a 3-column state."""
        n = self._top_split.count()
        return "review/top" if n == 3 else f"review/top{n}"

    #: QSettings prefix for each panel's shown/hidden choice.
    _SHOW_KEY = "review/show/"

    def _build_view_menu(self) -> None:
        """View: a checkable entry per panel. The window's own start shown, plugins' hidden."""
        menu = self._view_btn.menu()
        self._view_actions: dict = {}
        builtins = [
            ("inspector", "Inspector", self._inspector),
            ("timeline", "Timeline and tables", self._timeline_panel),
        ]
        self._add_view_action(menu, "sessions", "Sessions list", True, self._sync_pool)
        self._view_actions["sessions"].setToolTip("Shown when two or more sessions are open")
        menu.setToolTipsVisible(True)
        for key, label, widget in builtins:
            self._add_view_action(menu, key, label, True, lambda on, w=widget: w.setVisible(on))
        menu.addSeparator()
        menu.addAction("Trail length…", self._ask_trail_length)
        if self._panels.panels:
            menu.addSeparator()
        for panel in self._panels.panels:
            label = panel.title + ("" if panel.placement == "side" else "  (timeline tab)")
            self._add_view_action(
                menu,
                f"plugin/{panel.title}",
                label,
                False,
                lambda on, p=panel: self._show_plugin_panel(p, on),
            )

    def _ask_trail_length(self) -> None:
        trail = self._trail_s
        seconds, ok = QInputDialog.getDouble(
            self,
            "Trail length",
            "Seconds of path drawn behind the animal:",
            trail.value(),
            trail.minimum(),
            trail.maximum(),
            1,
        )
        if ok:
            trail.setValue(seconds)

    def _sync_pool(self, wanted: bool | None = None) -> None:
        """The sessions list: shown when wanted (View) and there is a choice to make."""
        if wanted is not None:
            self._pool_wanted = wanted
        shown = self._pool_wanted and self._pool.count() > 1
        self._pool.setVisible(shown)
        if shown:
            self._give_room(self._pool, 250)

    def _add_view_action(self, menu, key: str, label: str, default: bool, apply) -> None:
        action = menu.addAction(label)
        action.setCheckable(True)
        shown = bool(_settings().value(self._SHOW_KEY + key, default, type=bool))
        action.setChecked(shown)
        apply(shown)

        def toggled(on: bool) -> None:
            apply(on)
            _settings().setValue(self._SHOW_KEY + key, on)

        action.toggled.connect(toggled)
        self._view_actions[key] = action

    def _show_plugin_panel(self, panel, shown: bool) -> None:
        widget = panel.widget()
        if panel.placement == "side":
            widget.setVisible(shown)
            if shown:
                self._give_room(widget)
        else:
            tabs = self._timeline_panel
            index = tabs.indexOf(widget)
            if not shown and tabs.currentIndex() == index:
                tabs.setCurrentIndex(0)
            tabs.setTabVisible(index, shown)
            if shown:
                tabs.setCurrentIndex(index)
        # A hidden panel does no work: no sidecar loads, no per-frame redraws.
        self._panels.set_active(panel, shown)

    def _give_room(self, widget: QWidget, width: int = 420) -> None:
        """A column shown again after being saved hidden comes back at zero width."""
        split = self._top_split
        index = split.indexOf(widget)
        sizes = split.sizes()
        if index < 0 or sizes[index] > 0:
            return
        sizes[1] = max(sizes[1] - width, 200)
        sizes[index] = width
        split.setSizes(sizes)

    # ------------------------------------------------------------------
    # walkthrough

    def tour_targets(self) -> dict[str, QWidget | None]:
        """Widgets the Session Review walkthrough spotlights, by step key."""
        return {
            "open": self._open_btn,
            "open_folder": self._open_btn,
            "canvas": self._canvas,
            "ethogram": self._bar,
            "epoch_table": self._epoch,
            "zones": self._setup_btn,
            "export": self._export_menu_btn,
        }

    def start_tour(self) -> None:
        """Run the Session Review walkthrough (also the Tutorial button)."""
        from glider.gui.onboarding.tour import (
            SESSION_REVIEW_TOUR_COMPLETE_KEY,
            Tour,
            session_review_steps,
        )

        # Held on the instance: the overlay is parented to this window, and a
        # Tour that goes out of scope takes its overlay with it mid-step.
        self._tour = Tour(
            self,
            steps=session_review_steps(),
            complete_key=SESSION_REVIEW_TOUR_COMPLETE_KEY,
        )
        self._tour.finished.connect(self._back_to_empty)
        self._tour.start()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt override
        """Offer the walkthrough the first time this window is opened."""
        super().showEvent(event)
        from glider.gui.onboarding.tour import (
            SESSION_REVIEW_TOUR_COMPLETE_KEY,
            offer_tour_once,
            session_review_steps,
        )

        tour = offer_tour_once(self, session_review_steps(), SESSION_REVIEW_TOUR_COMPLETE_KEY)
        if tour is not None:
            tour.finished.connect(self._back_to_empty)

    def _back_to_empty(self) -> None:
        """The tour brings the editor forward to point at it; with nothing open, put the card back."""
        if not self._cohort:
            self._body.setCurrentIndex(0)

    def _refresh_bout_filter(self) -> None:
        """Repopulate the picker for the shown session, keeping the choice."""
        previous = self._bout_filter.currentData()
        self._bout_filter.blockSignals(True)
        self._bout_filter.clear()
        self._bout_filter.addItem("Any change", None)
        for name in self._bar.behavior_order():
            self._bout_filter.addItem(name, name)
        index = self._bout_filter.findData(previous)
        # A behavior the new session does not contain falls back to "any"
        # rather than silently stepping over nothing.
        self._bout_filter.setCurrentIndex(max(0, index))
        self._bout_filter.blockSignals(False)

    def _step_bout(self, direction: int) -> None:
        """Move the playhead to the next/previous bout start."""
        if self._view is None:
            return
        starts = self._view.bout_starts(self._bout_filter.currentData())
        if starts.size == 0:
            return
        first, last = self._bar.frame_bounds()
        starts = starts[(starts >= first) & (starts <= last)]
        if starts.size == 0:
            return
        if direction > 0:
            later = starts[starts > self._frame]
            target = int(later[0]) if later.size else int(starts[-1])
        else:
            earlier = starts[starts < self._frame]
            target = int(earlier[-1]) if earlier.size else int(starts[0])
        self._set_frame(target)

    def _describe_bout(self) -> str:
        """The bout under the playhead, as text."""
        bout = self._view.bout_at(self._frame) if self._view else None
        if bout is None:
            return "—"
        start, end, label = bout
        view = self._view
        # `end` is the bout's last row, which covers a whole row stride (the
        # classifier cadence), not one frame; and seconds come from the
        # session's clock, as every other duration here does. `end - start + 1`
        # frames at the nominal fps read a 1 s bout scored every third frame
        # as 0.93 s.
        stop = end + view._row_stride()
        return (
            f"{label or 'unscored'} · {view.span_s(start, stop):.2f} s · "
            f"{view.span_s(start, self._frame):.2f} s in"
        )

    # ------------------------------------------------------------------
    # loading

    def _open(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open ethogram", "", "Ethogram CSV (*.csv);;All Files (*)"
        )
        if path:
            self.load(Path(path))

    def _open_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open video", "", "Videos (*.mp4 *.avi *.mov *.mkv)"
        )
        if path:
            self.load_video(Path(path))

    def _open_recording(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Recording folder")
        if folder:
            self.open_path(Path(folder))

    def open_path(self, path: Path) -> None:
        """Open an ethogram CSV, a video, or a recording folder."""
        path = Path(path)
        # Reopening must read the disk again: a recording may still be growing.
        self._recordings.clear()
        if path.is_file():
            (self.load_video if is_video(path) else self.load)(path)
            return
        session = self._recording(path)
        problem = None
        if session is not None:
            try:
                view = SessionView.from_recording(session)
            except _UNREADABLE as e:
                # CV off writes no tracking CSV, and such a folder is the source
                # of an offline apply run: its one ethogram is what to open.
                problem = e
            else:
                self._cohort_root = None
                # A different session: the range (and its heatmap) belonged to
                # the one that just left, exactly as a single ethogram does.
                self._bar.clear_selection()
                self._set_cohort([(path, view)])
                return
        ethograms = sorted(path.rglob("ethogram_raw.csv"))
        if len(ethograms) == 1:
            self.load(ethograms[0])
            return
        # A folder of sessions -- a batch of tracked videos, several ethograms
        # -- is what "open this folder" means: all of them, as a cohort.
        if problem is None:
            try:
                sessions = discover_sessions(path)[0]
            except (OSError, ValueError):
                sessions = []
            if sessions:
                self.load_folder(path)
                return
        found = "no ethogram_raw.csv" if not ethograms else f"{len(ethograms)} ethograms"
        more = "  Use Open folder as cohort to load them all." if ethograms else ""
        recording = (
            "holds no GLIDER recording (no tracking, events or data CSV)"
            if problem is None
            else f"holds a GLIDER recording that could not be opened ({problem})"
        )
        QMessageBox.critical(self, "Open session", f"{path.name} {recording} and {found}.{more}")

    def load(self, ethogram_csv: Path, *, pose_csv: Path | None = None) -> None:
        """Load a single session, replacing whatever was open."""
        self._recordings.clear()
        try:
            view = SessionView.load(ethogram_csv, pose_csv=pose_csv)
        except _UNREADABLE as e:
            QMessageBox.critical(
                self,
                "Open session",
                describe_failure(
                    f"Could not open {Path(ethogram_csv).name}",
                    e,
                    next_step="Check the file is a GLIDER ethogram CSV and is not open in another program.",
                ),
            )
            return
        # A different recording: the range (and its heatmap) belonged to the
        # one that just left. Only switching within a cohort keeps it.
        self._bar.clear_selection()
        self._cohort_root = None
        self._set_cohort([(Path(ethogram_csv), view)])

    def load_video(self, video: Path) -> None:
        """Load a bare video (with its poses and pups, if the batch made them)."""
        self._recordings.clear()
        try:
            view = self._view_for(video)
        except _UNREADABLE as e:
            QMessageBox.critical(
                self,
                "Open video",
                describe_failure(
                    f"Could not open {video.name}",
                    e,
                    next_step="Check the video plays, and that its pose CSV sits beside it.",
                ),
            )
            return
        self._bar.clear_selection()
        self._cohort_root = None
        self._set_cohort([(Path(video), view)])

    def _view_for(self, path: Path, *, pose_csv: Path | None = None) -> SessionView:
        """The one place that decides how a session path is read."""
        path = Path(path)
        if path.is_dir():
            session = self._recording(path)
            if session is None:
                raise SessionViewError("not a readable recording")
            return SessionView.from_recording(session)
        if is_video(path):
            view = SessionView.from_video(path, pose_csv=pose_csv)
            # A scale set in the Retrieval tab is the video's scale, from the
            # moment it loads and whatever the experiment type: applied later,
            # cohort numbers would depend on which sessions had been visited.
            try:
                scale = load_setup(setup_path(path)).px_per_mm
            except SidecarError:
                scale = None  # the Retrieval tab says why the file is unreadable
            if scale:
                view.px_per_mm = scale
            return view
        return SessionView.load(path, pose_csv=pose_csv)

    def _open_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Folder of sessions")
        if folder:
            self.load_folder(Path(folder))

    def load_folder(self, root: Path) -> None:
        """Every ethogram and recording beneath ``root``, as one grouped cohort."""
        root = Path(root)
        self._recordings.clear()
        try:
            sources, warning = discover_sessions(root)
        except (OSError, ValueError) as e:
            QMessageBox.critical(
                self,
                "Open cohort",
                describe_failure(
                    f"Could not read {root}",
                    e,
                    next_step="Check the folder is still reachable, then open it again.",
                ),
            )
            return
        if not sources:
            QMessageBox.warning(
                self,
                "Open cohort",
                f"No sessions found under {root}.\n\nLooked for ethogram_raw.csv files, "
                "folders of GLIDER recording CSVs, and videos with pose or pup tracking.",
            )
            return
        loaded, ids, groups, failed = [], [], [], []
        for source in sources:
            try:
                view = self._view_for(source.path)
            except _UNREADABLE as e:  # one bad session must not lose the rest
                failed.append(f"{source.session_id}: {e}")
                continue
            loaded.append((source.path, view))
            ids.append(source.session_id)
            groups.append(source.group)
        if not loaded:
            QMessageBox.critical(
                self,
                "Open cohort",
                "No session in the cohort could be opened:\n\n"
                + ("\n".join(failed) or "nothing was found to load")
                + "\n\nCheck the files are GLIDER outputs and not open in another program.",
            )
            return
        self._cohort_root = root
        self._set_cohort(loaded, ids=ids, groups=groups)
        problems = ([warning] if warning else []) + (
            [f"{len(failed)} could not be read:\n" + "\n".join(failed[:8])] if failed else []
        )
        if problems:
            QMessageBox.warning(self, "Open cohort", "\n\n".join(problems))

    def load_many(self, ethograms: list[Path]) -> None:
        """Load a cohort. The first becomes the shown session."""
        self._recordings.clear()
        loaded: list[tuple[Path, SessionView]] = []
        failed: list[str] = []
        for path in ethograms:
            try:
                loaded.append((path, self._view_for(path)))
            except _UNREADABLE as e:  # one bad file must not lose the rest
                failed.append(f"{path.parent.name}: {e}")
        if not loaded:
            QMessageBox.critical(
                self,
                "Open cohort",
                "No session in the cohort could be opened:\n\n"
                + ("\n".join(failed) or "nothing was found to load")
                + "\n\nCheck the files are GLIDER outputs and not open in another program.",
            )
            return
        self._cohort_root = None
        self._set_cohort(loaded)
        if failed:
            QMessageBox.warning(
                self,
                "Open cohort",
                f"Loaded {len(loaded)}; {len(failed)} could not be read:\n\n"
                + "\n".join(failed[:8]),
            )

    def _set_cohort(self, loaded, *, ids=None, groups=None) -> None:
        """Make ``loaded`` the cohort and show its first session.

        Timelines are built up front: the sessions panel badges which sessions
        have hardware, and a recording is parsed once per cohort either way.
        """
        # A different cohort: the current range belonged to whatever experiment
        # was open before, and re-applying it here would measure a span chosen
        # in an unrelated cohort. `clear_selection()` alone doesn't reach this,
        # since a switch that lands on an animal the range never touched has
        # already left the bar with no selection to clear (see _show_session).
        self._current_span = None
        # Everything is built before anything is assigned, so a failure part
        # way leaves the cohort on screen whole rather than half replaced.
        loaded = list(loaded)
        ids = list(ids) if ids is not None else [session_id_for(p) for p, _ in loaded]
        groups = list(groups) if groups is not None else [""] * len(loaded)
        manifest_ids, ids = ids, _unique(ids)
        built = [self._timeline_for(path, view) for path, view in loaded]
        # Before any assignment too: an unreadable file pops a modal dialog,
        # whose event loop must still see the old cohort whole.
        cohort_store = (
            None
            if self._cohort_root is None
            else self._open_store(self._cohort_root / mk.COHORT_FILE, t0=None)
        )
        self._cohort, self._ids, self._groups = loaded, ids, groups
        self._manifest_ids = manifest_ids
        self._invalidate_cohort_cache()
        self._marker_stores = {}
        self._retrieval_state, self._retrievals = {}, {}
        self._arenas = {}
        self._cohort_store = cohort_store
        self._timelines = [timeline for timeline, _ in built]
        self._recordings_of = [recording for _, recording in built]
        self._body.setCurrentIndex(1)
        self._fill_pool(0)
        self._show_session(0)

    def set_groups(self, indices: list[int], group: str) -> None:
        """Put the sessions at ``indices`` in ``group`` ("" for none).

        A cohort opened as a folder keeps it in ``glider_project.json``, so the
        next open, the MCP tools and anything else reading the manifest agree.
        Sessions opened as files have no folder to hold one: the grouping
        lasts until they are closed, and the status bar says so.
        """
        group = group.strip()
        chosen = {i for i in indices if 0 <= i < len(self._cohort)}
        if not chosen:
            return
        # Two recordings sharing a name share one manifest record: grouping
        # one groups both, on disk and so on screen.
        names = {self._manifest_ids[i] for i in chosen}
        chosen |= {i for i, sid in enumerate(self._manifest_ids) if sid in names}
        if self._cohort_root is not None:
            if not self._save_groups(sorted(names), group):
                return
        else:
            self.statusBar().showMessage(
                "Groups set for this review only: open the sessions as a folder to save them.",
                8000,
            )
        for i in chosen:
            self._groups[i] = group
        # Every range's rows carry the group.
        self._invalidate_cohort_cache()
        self._fill_pool(self._shown)
        self._fill_epochs()

    def _save_groups(self, session_ids: list[str], group: str) -> bool:
        """Write the groups into the cohort's manifest; False if it could not be."""
        from glider.core.project import Project, ProjectError

        try:
            project = Project.load(self._cohort_root)
            for sid in session_ids:
                project.set_session(sid, group=group)
            path = project.save()
        except ProjectError as e:
            # Never saved over: the manifest holds the subject mapping too.
            QMessageBox.warning(
                self,
                "Set group",
                f"The groups were not set: {e}\n\nFix or remove it, then set the groups again.",
            )
            return False
        except OSError as e:
            QMessageBox.warning(
                self,
                "Set group",
                describe_failure(
                    "Could not save the groups",
                    e,
                    next_step=WRITE_NEXT_STEP,
                ),
            )
            return False
        self.statusBar().showMessage(f"Groups saved to {path.name}", 5000)
        return True

    def _fill_pool(self, selected: int) -> None:
        order = behavior_order(label for _, view in self._cohort for label in view.labels)
        self._pool.set_entries(
            [
                PoolEntry(
                    name=sid,
                    group=group,
                    duration_s=view.duration_s,
                    has_video=view.video_path is not None,
                    has_poses=view.pose_path is not None,
                    has_hardware=bool(timeline.lanes),
                    strip=ethogram_strip(view.labels, order),
                )
                for (_path, view), sid, group, timeline in zip(
                    self._cohort, self._ids, self._groups, self._timelines, strict=True
                )
            ]
        )
        self._pool.blockSignals(True)
        self._pool.select(selected)
        self._pool.blockSignals(False)
        self._sync_pool()

    def _reload_shown(self, *, pose_csv: Path | None = None) -> None:
        """Re-read the shown session in place, keeping the rest of the cohort.

        Keeps the session's pose CSV unless given another: one chosen by hand
        is recorded nowhere, so rediscovery would not find it again.
        """
        index = self._shown
        path, old = self._cohort[index]
        try:
            view = self._view_for(path, pose_csv=pose_csv or old.pose_path)
        except _UNREADABLE as e:
            QMessageBox.critical(
                self,
                "Open session",
                describe_failure(
                    f"Could not reload {Path(path).name}",
                    e,
                    next_step="Check the files are still there and not open in another program.",
                ),
            )
            return
        self._cohort[index] = (path, view)
        self._timelines[index], self._recordings_of[index] = self._timeline_for(path, view)
        # New poses may move the nose; the scale is re-read with the view.
        self._retrieval_state.pop(index, None)
        self._retrievals.pop(index, None)
        self._arenas.pop(index, None)
        self._invalidate_cohort_cache()
        self._fill_pool(index)
        self._show_session(index)

    def _recording(self, folder: Path):
        """The recording in ``folder`` (cached), or None."""
        folder = Path(folder).resolve()
        if folder not in self._recordings:
            try:
                self._recordings[folder] = _recording_or_none(folder)
            except (OSError, ValueError, KeyError):
                logger.debug("no usable recording in %s", folder, exc_info=True)
                self._recordings[folder] = None
        return self._recordings[folder]

    def _timeline_for(self, path: Path, view: SessionView):
        """``(timeline, recording)`` for a session.

        A recording folder is its own recording, and its behavior lanes come
        from its tracking (passing ``view`` too would draw them twice). An
        ethogram looks for the recording it was scored from, nearest first.
        """
        path = Path(path)
        if path.is_dir():
            session = self._recording(path)
            if session is not None:
                try:
                    return build_timeline(session, None), session
                except (OSError, ValueError, KeyError):
                    logger.debug("unusable events in %s", path, exc_info=True)
            return build_timeline(None, view), None
        for folder in recording_candidates(path, view.video_path):
            session = self._recording(folder)
            # Another video's recording would lend this session its timeline.
            if session is None or not recording_filmed(folder, view.video_path):
                continue
            try:
                timeline = build_timeline(session, view)
            except (OSError, ValueError, KeyError):
                logger.debug("unusable events in %s", folder, exc_info=True)
                self._recordings[folder] = None
                continue
            frame_map = timeline.frame_map
            if view.frame_times is None and frame_map is not None:
                if frame_map.source == "tracking":
                    # The recording knows when each frame happened; seconds and
                    # speeds in a range use that rather than one average fps.
                    view.frame_times = (frame_map.frames, frame_map.ms)
            return timeline, session
        return build_timeline(None, view), None

    def _on_session_picked(self, index: int) -> None:
        if 0 <= index < len(self._cohort):
            self._show_session(index)

    def _show_session(self, index: int) -> None:
        """Put one of the loaded sessions on screen, keeping the selected range.

        The range is the question being asked; switching which animal answers
        it must not silently reset it. It is kept in seconds on each session's
        own zero -- the time rule the epoch table uses -- and never re-derived
        from the animal on screen, so the inspector and the table's row for
        this animal describe the same stretch, and flicking between animals
        never moves it.
        """
        path, view = self._cohort[index]
        span = self._current_span
        self._shown = index
        # The bar drops its selection on a new session and says so; the range
        # itself is kept, in seconds, and re-applied below.
        self._switching = True
        try:
            self._adopt(path, view, self._timelines[index])
        finally:
            self._switching = False
        self._epoch.set_shown(index)
        if span is None:
            return
        bounds = self._scored_bounds(view)
        frames = (
            None
            if bounds is None
            else mk.frames_in(self._timelines[index], view.fps, *span, bounds)
        )
        self._switching = True
        try:
            if frames is not None:
                self._bar.set_selection(*frames)
            else:
                self._on_selection_cleared()
        finally:
            self._switching = False

    def _adopt(self, path: Path, view: SessionView, timeline) -> None:
        """Show an already-loaded session."""
        self._view = view
        self._ethogram_csv = Path(path)
        self._path_label.setText(_short_path(Path(path)))
        self._path_label.setToolTip(str(path))
        self._bar.set_session(view, timeline)
        self._canvas.set_hud_names(self._bar.behavior_order())
        self._bar.set_hidden(_settings().value(self._hidden_key(), [], type=list) or [])
        self._canvas.set_view(view)
        has_objects = bool(view.objects)
        self._transport.objects_on.setVisible(has_objects)
        self._transport.object_distance_on.setVisible(has_objects)
        self._transport.object_menu.menuAction().setVisible(has_objects)
        self._show_object_distance()
        found = self._arena_for(self._shown)
        self._canvas.set_arena(found[0] if found else None)
        self._inspector.set_has_arena(found is not None)
        self._canvas.set_grid(self._grid_n())
        self._restore_pairs()
        self._show_body_point()
        # The overlay belongs to the session that just left.
        self._canvas.set_heatmap(None)
        self._refresh_heatmap_export_state()
        self._refresh_bout_filter()
        self._apply_trail()
        self._inspector.clear_range()
        self._set_frame(self._bar.frame_bounds()[0])
        if self._timer.isActive():
            # The play interval is one frame of the session that left.
            self._timer.start(int(1000 / max(1.0, view.fps or 1.0)))
        # A recording has no pose sidecar to repair -- its poses are what the
        # rig logged live, and its resolution comes from the rig, not a CSV.
        is_recording = Path(path).is_dir()
        needs_poses = view.xy is None and not is_recording
        needs_size = view.xy is not None and view.resolution is None and not is_recording
        self._pick_poses_action.setVisible(needs_poses)
        self._fix_resolution_action.setVisible(needs_size)

        has_video = view.video_path is not None
        self._video_on.setEnabled(has_video)
        self._canvas.set_show_video(has_video and self._video_on.isChecked())

        # A recording's one keypoint is the tracked center, not a pose.
        poses = "centroid" if view.keypoint_names == ["centroid"] else "poses"
        if view.xy is None:
            self._session_state.set_state("warn", "No poses")
        elif not has_video:
            self._session_state.set_state("ok", f"{poses.capitalize()} only")
        elif not view.video_is_aligned:
            self._session_state.set_state("warn", "Video may not align")
        else:
            self._session_state.set_state("ok", f"Video + {poses}")
        lanes = timeline.lanes if timeline is not None else []
        self._hw_pill.setVisible(bool(lanes))
        if lanes and timeline.frame_map is None:
            # The recording logged device events but no per-frame timing (CV
            # was off), so nothing places them against this video: the lanes
            # are not drawn, and blank rows would read as an idle rig.
            self._hw_pill.set_state("warn", f"Hardware · {len(lanes)} lanes not placed")
            self._hw_pill.setToolTip(
                "This recording has no tracking CSV, so there is no frame timing to place "
                "device events against the video. Hardware lanes and hardware-in-range "
                "are not shown."
            )
        else:
            self._hw_pill.set_state("ok", f"Hardware · {len(lanes)} lanes")
            self._hw_pill.setToolTip("")
        self._sync_retrieval()
        self._show_scale()
        self._show_fps(view)

        self._show_session_text(path, view)
        self._publish_markers()
        self._publish_panels(path, view)

    def _publish_panels(self, path: Path, view: SessionView) -> None:
        """Tell plugin panels which session is on screen."""
        if not self._panels.panels:
            return
        from glider.gui.review.extensions import ReviewContext

        found = self._arena_for(self._shown)
        self._panels.set_session(
            ReviewContext(
                view=view,
                source=Path(path),
                arena=found[0] if found else None,
                frame_bounds=tuple(self._bar.frame_bounds()),
                seek=self._set_frame,
                data_changed=self._plugin_data_changed,
            )
        )
        self._panels.set_frame(self._frame)

    def _plugin_data_changed(self) -> None:
        """A panel wrote new data (e.g. computed a session): range numbers are stale."""
        self._invalidate_cohort_cache()
        self._fill_epochs()

    def _show_session_text(self, path: Path, view: SessionView) -> None:
        """The Session tab: what was found for the session, and what is missing."""
        is_recording = Path(path).is_dir()
        has_video = view.video_path is not None
        found = f"  Poses: {view.pose_path.name}." if view.pose_path else "  No poses found."
        if is_recording:
            position = (
                "position is the tracked centroid"
                if view.keypoint_names == ["centroid"]
                else "poses are the keypoints the rig's pose model logged live"
            )
            found = f"  Live recording: labels are the rig's behavioral_state; {position}." + found
        if has_video:
            found += f"  Video: {view.video_path.name}."
            # An empty ethogram has no last frame to compare against.
            if not view.video_is_aligned and view.n_rows:
                found += (
                    f"  ⚠ It has {view.video_frames:,} frames against the session's "
                    f"{int(view.frames[-1]) - view.first_video_frame + 1:,}, "
                    "so frames may not line up."
                )
        self._session_text.setText(
            f"{view.n_rows:,} scored rows at {view.fps:.2f} fps "
            f"({view.duration_s / 60:.1f} min)."
            + found
            + ("" if view.px_per_mm else "  No calibration found: distances unavailable.")
        )

    def _show_scale(self) -> None:
        # Set scale measures a pup video and keeps it in that video's setup.
        settable = self._editable_state() is not None
        self._scale_action.setEnabled(settable)
        self._scale_pill.setVisible(True)
        if self._view.px_per_mm:
            self._scale_pill.set_state("idle", f"{self._view.px_per_mm:.2f} px/mm")
            self._scale_pill.set_clickable(False, "")
        elif settable:
            self._scale_pill.set_state("warn", "Uncalibrated · Set scale…")
            self._scale_pill.set_clickable(True, "Measure the scale on this video")
        else:
            self._scale_pill.set_state("warn", "Uncalibrated")
            self._scale_pill.set_clickable(False, "No calibration found: distances unavailable")

    # ------------------------------------------------------------------
    # pup retrieval

    def _sync_retrieval(self) -> None:
        """The Retrieval tab: shown under a pup-retrieval preset, filled for the shown session.

        Runs on every session shown, so it only reads the score cache; nothing
        is re-scored unless a setup changed.
        """
        gate = self._has_analysis(ANALYSIS_PUP_RETRIEVAL)
        self._retrieval_synced = (gate, self._shown)
        on = gate and 0 <= self._shown < len(self._cohort)
        self._inspector.set_retrieval_visible(on)
        if on:
            self._show_retrieval()
        else:
            self._publish_retrieval()  # takes the last session's pups off the video

    def _retrieval_folder(self, index: int | None = None) -> Path:
        """Where ``retrieval_protocol.json`` lives: the cohort root, else the video's folder."""
        if self._cohort_root is not None:
            return self._cohort_root
        return self._session_folder(self._shown if index is None else index)

    def _state(self, index: int) -> _RetrievalState:
        """A video's retrieval sidecars, read once per cohort.

        A file that exists but cannot be read leaves what it holds read-only,
        with the reason on the tab, and is never written over.
        """
        state = self._retrieval_state.get(index)
        if state is not None:
            return state
        state = _RetrievalState(RetrievalSetup(), RetrievalProtocol())
        try:
            state.setup = load_setup(setup_path(self._cohort[index][0]))
        except SidecarError as e:
            state.setup_writable, state.setup_error = False, str(e)
        try:
            state.protocol = load_protocol(self._retrieval_folder(index))
        except SidecarError as e:
            state.protocol_writable, state.protocol_error = False, str(e)
        self._retrieval_state[index] = state
        return state

    @staticmethod
    def _nose_xy(view: SessionView, protocol: RetrievalProtocol) -> np.ndarray | None:
        """The dam's nose, (F, 2) px, or None if the pose has no such keypoint."""
        if view.xy is None or protocol.nose_keypoint not in view.keypoint_names:
            return None
        return view.xy[:, view.keypoint_names.index(protocol.nose_keypoint), :]

    def _retrieval_for(self, index: int) -> SessionRetrieval | None:
        """The session's score, or None -- ``self._retrievals[index]`` then says why."""
        if index not in self._retrievals:
            self._retrievals[index] = self._score(index)
        result = self._retrievals[index]
        return None if isinstance(result, str) else result

    def _score_cohort(self) -> None:
        """Score every pup session not scored yet, under a wait cursor.

        The nose-to-pup pass takes ~0.3 s a session on this thread, so a
        cohort-wide table or export would otherwise freeze the window for
        seconds with no sign why -- and a force-quit takes GLIDER with it.
        ponytail: no worker thread; the score cache makes it once per session.
        """
        pending = [
            index
            for index, (_path, view) in enumerate(self._cohort)
            if view.pups is not None and index not in self._retrievals
        ]
        if not pending:
            return
        text = f"Scoring {len(pending)} session{'s' if len(pending) != 1 else ''}…"
        bar = self.statusBar()
        bar.showMessage(text)
        bar.repaint()  # now: the scoring holds the event loop until it is done
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            for index in pending:
                self._retrieval_for(index)
        finally:
            QApplication.restoreOverrideCursor()
            if bar.currentMessage() == text:
                bar.clearMessage()

    def _show_fps(self, view: SessionView) -> None:
        """Say when the session's times rest on an assumed frame rate."""
        note = view.fps_note
        self._fps_pill.setVisible(note is not None)
        if note is not None:
            self._fps_pill.set_state("warn", f"Assumed {view.fps:g} fps")
            self._fps_pill.setToolTip(note)

    def _score(self, index: int) -> SessionRetrieval | str:
        view = self._cohort[index][1]
        if view.pups is None:
            return _NO_PUPS
        state = self._state(index)
        if not state.protocol_writable:
            return state.protocol_error  # never scored under rules nobody chose
        if view.resolution is None:
            return "No video frame size"
        setup = _with_scale(state.setup, view)
        nose = self._nose_xy(view, state.protocol)
        # The nose-to-pup distances take ~0.5 s, so only for a setup that can
        # score; otherwise score_session says what is missing without them.
        ready = setup.nests and setup.trial_start_s is not None and (setup.px_per_mm or 0) > 0
        if ready and nose is not None and state.nose_pup_px is None:
            state.nose_pup_px = nose_to_pup_px(view.pups, nose)
        try:
            return score_session(
                view.pups,
                nose,
                fps=view.fps,
                size=view.resolution,
                setup=setup,
                protocol=state.protocol,
                nose_pup_px=state.nose_pup_px,
            )
        # NotScorable is one; the rest are a setup that read fine but cannot
        # be measured (a nest outline that covers no pixel of the frame), and
        # an exception escaping a Qt slot would reach only the generic
        # unexpected-error notice instead of a message the panel can show.
        except ValueError as e:
            return str(e)

    def _show_retrieval(self) -> None:
        """Fill the Retrieval tab for the shown session, from the score cache."""
        index = self._shown
        view = self._cohort[index][1]
        panel = self._inspector.retrieval
        result = self._retrieval_for(index)
        if view.pups is None:
            panel.show_setup(
                RetrievalSetup(), RetrievalProtocol(), writable=False, protocol_writable=False
            )
        else:
            state = self._state(index)
            # An unreadable protocol is the score's reason (_score), not repeated here.
            panel.show_setup(
                _with_scale(state.setup, view),
                state.protocol,
                writable=state.setup_writable,
                protocol_writable=state.protocol_writable,
                error=state.setup_error,
                n_pups=view.pups.n_pups,
            )
        panel.show_result(result, "" if result is not None else self._retrievals[index])
        self._publish_retrieval()

    def _publish_retrieval(self) -> None:
        """Hand the shown score to the viewer and the timeline. Later tasks add to this.

        The viewer draws the nest in force, each pup and the nose line, under a
        pup-retrieval preset for a session with pups only; anything else gets
        an empty overlay and no Pups toggle. The timeline gets pup lanes only
        for a scored session under that preset. The HUD is redrawn either way.
        """
        shown = 0 <= self._shown < len(self._cohort)
        view = self._cohort[self._shown][1] if shown else None
        on = (
            view is not None
            and view.pups is not None
            and self._has_analysis(ANALYSIS_PUP_RETRIEVAL)
        )
        self._transport.pups_on.setVisible(on)
        lanes = None
        if on:
            state = self._state(self._shown)
            result = self._retrievals.get(self._shown)
            result = None if isinstance(result, str) else result

            def nest_at(frame: int):
                period = state.setup.nest_at(frame / view.fps)
                return None if period is None else period.zone

            self._canvas.set_retrieval(view.pups, result, nest_at)
            if result is not None:
                lanes = _retrieval_lanes(result, state.setup)
        else:
            self._canvas.set_retrieval(None, None, None)
        self._bar.set_retrieval(lanes)
        self._canvas.set_hud(self._hud_behavior(), self._hud_chips())

    def _refresh_retrieval(self) -> None:
        """Re-score the shown session after its setup changed, and show it."""
        self._retrievals.pop(self._shown, None)
        self._invalidate_cohort_cache()
        self._show_retrieval()

    def _editable_state(self) -> _RetrievalState | None:
        """The shown video's retrieval state if its setup may be changed, else None."""
        if not 0 <= self._shown < len(self._cohort) or self._view.pups is None:
            return None
        state = self._state(self._shown)
        return state if state.setup_writable else None

    def _save_setup(self, index: int, failures: list[str] | None = None) -> bool:
        """Write the session's setup file; False if it could not be.

        Why goes in a dialog, or onto *failures* for the caller to show once:
        a whole-cohort Set scale must not pop one dialog per session.
        """
        state = self._state(index)
        if not state.setup_writable:
            return False
        path = setup_path(self._cohort[index][0])
        try:
            save_setup(path, state.setup)
        except OSError as e:
            reason = f"Could not save {path.name}: {e}"
            if failures is None:
                QMessageBox.critical(self, "Retrieval", f"{reason}\n\n{WRITE_NEXT_STEP}")
            else:
                failures.append(reason)
            return False
        return True

    def _set_trial_start(self) -> None:
        """The playhead becomes the trial start, in seconds from the video's first frame."""
        state = self._editable_state()
        if state is None:
            return
        state.setup.trial_start_s = round(self._frame / self._view.fps, 3)
        self._save_setup(self._shown)
        self._refresh_retrieval()

    def _remove_nest(self, period: int) -> None:
        state = self._editable_state()
        if state is None or not 0 <= period < len(state.setup.nests):
            return
        state.setup.remove_nest(period)
        self._save_setup(self._shown)
        self._refresh_retrieval()

    def _run_zone_dialog(self, frame, config):
        """The zone editor on *frame*: the edited *config*, or None if canceled."""
        from glider.gui.dialogs.zone_dialog import ZoneDialog

        dialog = ZoneDialog(
            None, config, parent=self, frame=frame, calibration=self._zone_calibration()
        )
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return None
            return dialog.get_zone_configuration()
        finally:
            dialog.deleteLater()

    def _zone_calibration(self):
        """What lets the zone editor size zones in cm on the shown session's video.

        The session's arena when one is drawn, so sizes follow the camera's
        perspective; else its px/mm as a plain scale; else None, and sizes stay
        in pixels.
        """
        found = self._arena_for(self._shown)
        if found is not None:
            return found[0]
        if self._view is not None and self._view.px_per_mm:
            from glider.gui.dialogs.zone_dialog import FrameScale

            return FrameScale(float(self._view.px_per_mm))
        return None

    def _redraw_nest(self) -> None:
        """The nest outlined on the frame on screen, in force from the playhead on.

        A dam drags her nest, so each redraw adds a period rather than
        replacing the outline; the first one always runs from 0:00.
        """
        state = self._editable_state()
        if state is None:
            return
        frame = self._canvas.current_frame()
        if frame is None:
            QMessageBox.warning(
                self,
                "Nest",
                "The nest is drawn on a video frame, and this video could not be read. "
                "Check the video plays in a video player, or pick another one.",
            )
            return
        from glider.vision.zones import Zone, ZoneConfiguration

        # Rounded down to the millisecond, never up: it is read back as
        # "from_s <= frame / fps", and rounding up left the frame the nest was
        # drawn on scored against the previous outline.
        t = math.floor(self._frame / self._view.fps * 1000.0) / 1000.0
        current = state.setup.nest_at(t)
        # The dialog edits its config in place: hand it a copy, so a
        # canceled edit leaves the saved outline as it was.
        config = ZoneConfiguration(
            zones=[Zone.from_dict(current.zone.to_dict())] if current else []
        )
        result = self._run_zone_dialog(frame, config)
        if result is None or not result.zones:
            return
        # The dialog only adds zones, so the outline just drawn is the last one;
        # the seeded copy keeps its id, so OK without drawing is no change.
        drawn = result.zones[-1]
        if current is not None and drawn.id == current.zone.id:
            return
        state.setup.set_nest(t, drawn)
        self._save_setup(self._shown)
        self._refresh_retrieval()

    def _run_scale_dialog(self, video: Path) -> tuple[float, bool] | None:
        """The arena outlined on *video*: ``(px_per_mm, for_the_whole_cohort)``, or None."""
        from glider.gui.dialogs.arena_dialog import ArenaDialog
        from glider.vision.frame_provider import VideoFrameProvider

        provider = VideoFrameProvider(video)
        grabbed = provider.get_frame() if provider.is_connected else None
        if grabbed is None:
            provider.release()
            QMessageBox.warning(
                self,
                "Set scale",
                f"{video.name} could not be opened. Check the video plays in a video player, or pick another one.",
            )
            return None

        def scrub(index: int):
            provider.seek(index)
            frame = provider.get_frame()
            return None if frame is None else frame[0]

        dialog = None
        try:
            dialog = ArenaDialog(
                grabbed[0],
                title=video.name,
                parent=self,
                frame_count=provider.frame_count,
                on_scrub=scrub,
            )
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return None
            calibration = dialog.calibration()
        finally:
            if dialog is not None:
                dialog.deleteLater()
            provider.release()
        if calibration is None:
            return None
        px_per_mm = float(calibration.pixels_per_mm) if calibration.is_calibrated else 0.0
        if px_per_mm <= 0:
            return None
        # Asked after the measuring rather than as a box inside it: the
        # arena dialog is shared with the rig and the batch tool.
        whole = sum(view.pups is not None for _path, view in self._cohort) > 1 and (
            QMessageBox.question(
                self,
                "Set scale",
                f"Use {px_per_mm:.2f} px/mm for every session in this cohort?",
                defaultButton=QMessageBox.StandardButton.Yes,
            )
            == QMessageBox.StandardButton.Yes
        )
        return px_per_mm, whole

    def _set_scale(self) -> None:
        """Measure the scale on the shown video, for it or for every pup video in the cohort.

        Each video keeps the scale in its own setup, and its view takes it now:
        showing a session never applies one (see _view_for).
        """
        if self._editable_state() is None:
            return
        answer = self._run_scale_dialog(Path(self._cohort[self._shown][0]))
        if answer is None:
            return
        px_per_mm, whole_cohort = answer
        set_for, kept, unsaved, failures = 0, [], [], []
        for index in range(len(self._cohort)) if whole_cohort else [self._shown]:
            view = self._cohort[index][1]
            if view.pups is None:
                continue
            state = self._state(index)
            if not state.setup_writable:
                # Its file is never overwritten, and a scale held only in
                # memory would disagree with that file on the next load.
                kept.append(self._ids[index])
                continue
            old = state.setup.px_per_mm
            state.setup.px_per_mm = px_per_mm
            if not self._save_setup(index, failures):
                state.setup.px_per_mm = old  # likewise: memory agrees with the file
                unsaved.append(self._ids[index])
                continue
            view.px_per_mm = px_per_mm
            self._retrievals.pop(index, None)
            set_for += 1
        self._refresh_retrieval()  # also drops the cohort's rows, measured at the old scale
        self._show_scale()
        self._show_session_text(*self._cohort[self._shown])
        selection = self._bar.selection()
        if selection is not None:
            self._on_selection(*selection)  # its distances were in the old scale too
        else:
            self._fill_epochs()
        # After the refill, which may score the cohort under its own message.
        message = f"Scale set for {set_for} session{'s' if set_for != 1 else ''}"
        if kept:
            whose = "its retrieval file" if len(kept) == 1 else "their retrieval files"
            message += f"; kept the old scale for {', '.join(kept)} ({whose} could not be read)"
        if unsaved:
            message += f"; could not save the scale for {', '.join(unsaved)}"
        self.statusBar().showMessage(message, 15000)
        if failures:
            QMessageBox.critical(
                self,
                "Set scale",
                "The scale was not set for every session:\n\n"
                + "\n".join(failures)
                + f"\n\n{WRITE_NEXT_STEP}",
            )

    def _run_protocol_dialog(self, protocol: RetrievalProtocol, keypoints: list[str]):
        """The protocol as edited, or None if canceled."""
        from glider.gui.review.protocol_dialog import ProtocolDialog

        dialog = ProtocolDialog(protocol, keypoints, self._retrieval_folder(), parent=self)
        try:
            return dialog.protocol() if dialog.exec() == QDialog.DialogCode.Accepted else None
        finally:
            dialog.deleteLater()

    def _edit_protocol(self) -> None:
        """Edit the rules every video in the protocol's folder is scored by, and re-score."""
        if not 0 <= self._shown < len(self._cohort) or self._view.pups is None:
            return
        state = self._state(self._shown)
        if not state.protocol_writable:
            self.statusBar().showMessage(state.protocol_error, 8000)
            return
        new = self._run_protocol_dialog(state.protocol, list(self._view.keypoint_names))
        if new is None:
            return
        folder = self._retrieval_folder()
        try:
            save_protocol(folder, new)
        except OSError as e:
            QMessageBox.critical(
                self,
                "Retrieval thresholds",
                describe_failure(
                    f"Could not save {PROTOCOL_FILE}",
                    e,
                    next_step=WRITE_NEXT_STEP,
                ),
            )
            return
        # Sessions opened one by one can come from different folders, each
        # with its own file; only those read from this one follow it.
        for index, other in self._retrieval_state.items():
            if self._retrieval_folder(index) != folder:
                continue
            if other.protocol.nose_keypoint != new.nose_keypoint:
                other.nose_pup_px = None  # measured from the old nose
            other.protocol = new
        self._retrievals.clear()
        self._refresh_retrieval()

    # ------------------------------------------------------------------

    def _hidden_key(self) -> str:
        """Per session on disk: ids repeat across cohorts (sessions/m01/)."""
        if not 0 <= self._shown < len(self._cohort):
            return "review/hidden/none"
        path = str(Path(self._cohort[self._shown][0]).resolve())
        return f"review/hidden/{hashlib.sha1(path.encode('utf-8')).hexdigest()[:16]}"

    def _pairs_key(self) -> str:
        """Per keypoint set: the same model's sessions share their chosen pairs."""
        names = "|".join(self._view.keypoint_names) if self._view is not None else ""
        return f"review/kp_pairs/{hashlib.sha1(names.encode('utf-8')).hexdigest()[:16]}"

    def _restore_pairs(self) -> None:
        saved = _settings().value(self._pairs_key(), None, type=list)
        if not saved:
            self._canvas.set_pairs(None)
            return
        try:
            pairs = [tuple(int(v) for v in str(item).split("-")) for item in saved]
        except ValueError:
            pairs = None
        self._canvas.set_pairs(pairs)

    def _set_pairs(self, pairs) -> None:
        self._canvas.set_pairs(pairs)
        if pairs is None:
            _settings().remove(self._pairs_key())
        else:
            _settings().setValue(self._pairs_key(), [f"{i}-{j}" for i, j in pairs])
        # Choosing pairs is asking to see them.
        self._transport.distances_on.setChecked(True)

    def _pairs_menu(self, menu: QMenu | None = None) -> QMenu:
        """Which keypoint pairs the Distances overlay measures (fills *menu* afresh)."""
        from glider.gui.review.viewer import all_pairs

        menu = QMenu(self) if menu is None else menu
        menu.clear()
        names = list(self._view.keypoint_names) if self._view is not None else []
        if len(names) < 2:
            menu.addAction("Needs two or more keypoints").setEnabled(False)
            return menu
        current = set(self._canvas.pairs())
        menu.addAction("Default pairs", lambda: self._set_pairs(None))
        menu.addAction("All pairs", lambda: self._set_pairs(all_pairs(names)))
        menu.addAction("None", lambda: self._set_pairs([]))
        menu.addSeparator()
        for pair in all_pairs(names):
            i, j = pair
            action = menu.addAction(f"{names[i]} – {names[j]}")
            action.setCheckable(True)
            action.setChecked(pair in current)
            action.toggled.connect(
                lambda on, p=pair: self._set_pairs(
                    sorted(set(self._canvas.pairs()) | {p})
                    if on
                    else [q for q in self._canvas.pairs() if q != p]
                )
            )
        return menu

    @staticmethod
    def _body_point_key(names) -> str:
        """Per keypoint set, like the distance pairs: a model's sessions share it."""
        joined = "|".join(names)
        return f"review/body_point/{hashlib.sha1(joined.encode('utf-8')).hexdigest()[:16]}"

    def _body_point(self, view=None) -> list[str]:
        """The keypoints the heatmap and zones use for *view*; [] is the centroid.

        Looked up per session rather than held once for the window: the
        cohort's zone columns are computed for every animal, and a cohort can
        mix keypoint sets. Names that set does not have are dropped, so a
        stale choice falls back to the centroid instead of blanking the zones.
        """
        target = view if view is not None else self._view
        if target is None:
            return []
        names = list(target.keypoint_names)
        saved = _settings().value(self._body_point_key(names), [], type=list) or []
        return [n for n in names if n in {str(v) for v in saved}]

    def _set_body_point(self, points: list[str]) -> None:
        if self._view is None:
            return
        key = self._body_point_key(self._view.keypoint_names)
        if points:
            _settings().setValue(key, list(points))
        else:
            _settings().remove(key)
        self._show_body_point()
        self._invalidate_cohort_cache()
        from glider.analysis.behavior.spatial import describe_point

        self.statusBar().showMessage(f"Heatmap and zones now use: {describe_point(points)}", 8000)
        selection = self._bar.selection()
        if selection is not None:
            self._on_selection(*selection)
        self._fill_epochs()

    def _toggle_body_point(self, name: str, on: bool) -> None:
        chosen = set(self._body_point()) | {name} if on else set(self._body_point()) - {name}
        self._set_body_point([k for k in self._view.keypoint_names if k in chosen])

    def _show_body_point(self) -> None:
        """Name the body point on the toggles and the zone table."""
        from glider.analysis.behavior.spatial import describe_point

        chosen = self._body_point()
        point = describe_point(chosen)
        rule = "inside when any of them is" if len(chosen) > 1 else "inside when it is"
        t = self._transport
        t.heatmap_on.setToolTip(
            f"Where the animal spent the selected range, by {point}. "
            "Overlays ▸ Measured from chooses the keypoints."
        )
        t.zones_on.setToolTip(
            f"Outline the loaded zones. Time in zone is scored from {point} "
            f"({rule}). Overlays ▸ Measured from chooses the keypoints."
        )
        self._inspector.set_zone_point(point)

    def _body_point_menu(self, menu: QMenu | None = None) -> QMenu:
        """Which keypoints the heatmap and zone occupancy are measured from."""
        menu = QMenu(self) if menu is None else menu
        menu.clear()
        names = list(self._view.keypoint_names) if self._view is not None else []
        current = self._body_point()
        centroid = menu.addAction("Centroid (all keypoints)", lambda: self._set_body_point([]))
        centroid.setCheckable(True)
        centroid.setChecked(not current)
        if len(names) < 2:
            return menu
        menu.addSeparator()
        note = menu.addAction("Several: heatmap at their mean, in a zone if any is")
        note.setEnabled(False)
        for name in names:
            action = menu.addAction(name)
            action.setCheckable(True)
            action.setChecked(name in current)
            action.toggled.connect(lambda on, n=name: self._toggle_body_point(n, on))
        return menu

    # ------------------------------------------------------------------
    # distance to tracked objects
    # ------------------------------------------------------------------

    @staticmethod
    def _object_point_key(names) -> str:
        """Per keypoint set, like the body point: a model's sessions share it."""
        joined = "|".join(names)
        return f"review/object_point/{hashlib.sha1(joined.encode('utf-8')).hexdigest()[:16]}"

    def _object_point(self, view=None) -> str:
        """The body point object distances are measured from, for *view*.

        The nose where the keypoint set has one -- what touches an object
        first -- and the centroid otherwise, until the reviewer picks another.
        A saved name the set does not have falls back the same way.
        """
        from glider.analysis.behavior.spatial import CENTROID

        target = view if view is not None else self._view
        if target is None:
            return CENTROID
        names = list(target.keypoint_names)
        saved = _settings().value(self._object_point_key(names), "", type=str)
        if saved == CENTROID or saved in names:
            return saved
        return "nose" if "nose" in names else CENTROID

    def _object_target(self) -> str:
        """What the overlay measures to: ``center`` or ``edge`` (the default)."""
        saved = _settings().value("review/object_target", "edge", type=str)
        if saved == "centre":  # written before the spelling changed
            saved = "center"
        return saved if saved in ("center", "edge") else "edge"

    def _set_object_point(self, point: str) -> None:
        if self._view is None:
            return
        _settings().setValue(self._object_point_key(self._view.keypoint_names), point)
        self._after_object_setting()

    def _set_object_target(self, target: str) -> None:
        _settings().setValue("review/object_target", target)
        self._after_object_setting()

    def _after_object_setting(self) -> None:
        """Redraw the line and recompute the range columns that name the point."""
        self._invalidate_cohort_cache()
        self._show_object_distance()
        # Choosing what to measure is asking to see it.
        self._transport.object_distance_on.setChecked(True)
        self._fill_epochs()

    def _show_object_distance(self) -> None:
        """Hand the canvas the shown animal's body point and the chosen target."""
        from glider.analysis.behavior.spatial import SpatialError, describe_point, position_track

        view = self._view
        if view is None or not view.objects or view.xy is None:
            self._canvas.set_object_distance(None, self._object_target())
            return
        point = self._object_point(view)
        try:
            track = position_track(view, point)
        except SpatialError:
            track = None
        self._canvas.set_object_distance(track, self._object_target())
        self._transport.object_distance_on.setToolTip(
            f"Line and distance from {describe_point(point)} to each object's "
            f"{'nearest edge' if self._object_target() == 'edge' else 'center'}. "
            "Overlays ▸ Object distance from chooses both."
        )

    def _object_distance_menu(self, menu: QMenu | None = None) -> QMenu:
        """The body point object distances are measured from, and to what."""
        from glider.analysis.behavior.spatial import CENTROID

        menu = QMenu(self) if menu is None else menu
        menu.clear()
        current = self._object_point()
        names = list(self._view.keypoint_names) if self._view is not None else []
        for label, value in [("Centroid (all keypoints)", CENTROID), *((n, n) for n in names)]:
            if value == CENTROID and names == [CENTROID]:
                continue
            action = menu.addAction(label, lambda v=value: self._set_object_point(v))
            action.setCheckable(True)
            action.setChecked(value == current)
        menu.addSeparator()
        note = menu.addAction("Measured to")
        note.setEnabled(False)
        target = self._object_target()
        for label, value in (("Nearest edge of the box", "edge"), ("Object center", "center")):
            action = menu.addAction(label, lambda v=value: self._set_object_target(v))
            action.setCheckable(True)
            action.setChecked(value == target)
        return menu

    def _export_object_distance(self) -> None:
        """``<stem>_object_distance.csv`` per session with objects: every frame, every object."""
        from glider.analysis.behavior.object_distance import object_distance_frame
        from glider.analysis.behavior.spatial import SpatialError

        sessions = [
            (i, view)
            for i, (_p, view) in enumerate(self._cohort)
            if view.objects and view.xy is not None
        ]
        if not sessions:
            QMessageBox.information(
                self,
                "Object distance",
                "No session has a tracked object. Run a detection model over the video "
                "in Batch Pose Tracking first.",
            )
            return
        folder = QFileDialog.getExistingDirectory(self, "Export object distance per frame")
        if not folder:
            return
        folder = Path(folder)
        taken: set[str] = set()
        written, skipped = 0, []
        try:
            for index, view in sessions:
                stem = name = self._cohort[index][0].stem
                n = 1
                while name.casefold() in taken:
                    n += 1
                    name = f"{stem} ({n})"
                taken.add(name.casefold())
                try:
                    frame = object_distance_frame(view, self._object_point(view))
                except SpatialError as e:
                    skipped.append(f"{self._ids[index]} ({e})")
                    continue
                frame.to_csv(folder / f"{name}_object_distance.csv", index=False)
                written += 1
        except OSError as e:
            QMessageBox.critical(
                self,
                "Object distance",
                describe_failure(f"Could not write to {folder}", e, next_step=WRITE_NEXT_STEP),
            )
            return
        note = f"; skipped {', '.join(skipped)}" if skipped else ""
        self.statusBar().showMessage(
            f"Wrote {written} object distance file(s) to {folder}{note}", 10000
        )

    def _remember_hidden(self, keys: list) -> None:
        # Only on a change: _adopt's own set_hidden echoes the saved list back.
        key = self._hidden_key()
        if self._cohort and list(keys) != (_settings().value(key, [], type=list) or []):
            _settings().setValue(key, list(keys))

    # ------------------------------------------------------------------
    # playback

    def keyPressEvent(self, event):  # noqa: N802 - Qt override
        """Frame-accurate scrubbing from the keyboard.

        Dragging the ethogram is fast but coarse — on a 45,000-frame session
        one pixel is tens of frames, so a bout boundary cannot be found with
        the mouse at all. Left/Right step exactly one frame; shift steps ten
        and ctrl a second, for covering ground without losing precision.

        ``[`` and ``]`` jump straight to the previous/next bout, which is the
        movement review actually consists of: the frames worth stopping on are
        the boundaries, and stepping to them beats hunting for them.
        """
        if self._view is None:
            super().keyPressEvent(event)
            return

        if event.key() == Qt.Key.Key_A and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self._select_all()
            event.accept()
            return

        shortcut = event.modifiers() & (
            Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier
        )
        if event.key() in _EDIT_KEYS and not shortcut:
            # Held J/L would otherwise double the rate at the key-repeat rate.
            if not (event.isAutoRepeat() and event.key() in (Qt.Key.Key_J, Qt.Key.Key_L)):
                self._edit_key(event.key(), event.modifiers())
            event.accept()
            return

        if event.key() in (Qt.Key.Key_M, Qt.Key.Key_Up, Qt.Key.Key_Down) and not shortcut:
            if not event.isAutoRepeat() or event.key() != Qt.Key.Key_M:
                if event.key() == Qt.Key.Key_Up:
                    self._step_marker(-1)
                elif event.key() == Qt.Key.Key_Down:
                    self._step_marker(1)
                elif event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                    self._add_range_marker()
                else:
                    self._add_point_marker()
            event.accept()
            return

        key = event.key()
        if key not in (
            Qt.Key.Key_Left,
            Qt.Key.Key_Right,
            Qt.Key.Key_Home,
            Qt.Key.Key_End,
            Qt.Key.Key_Space,
            Qt.Key.Key_BracketLeft,
            Qt.Key.Key_BracketRight,
        ):
            super().keyPressEvent(event)
            return

        if key == Qt.Key.Key_Space:
            self._toggle_play()
            event.accept()
            return

        if key in (Qt.Key.Key_BracketLeft, Qt.Key.Key_BracketRight):
            self._step_bout(1 if key == Qt.Key.Key_BracketRight else -1)
            event.accept()
            return

        first, last = self._bar.frame_bounds()
        if key == Qt.Key.Key_Home:
            target = first
        elif key == Qt.Key.Key_End:
            target = last
        else:
            modifiers = event.modifiers()
            if modifiers & Qt.KeyboardModifier.ControlModifier:
                step = max(1, int(round(self._view.fps)))
            elif modifiers & Qt.KeyboardModifier.ShiftModifier:
                step = 10
            else:
                step = 1
            if key == Qt.Key.Key_Left:
                step = -step
            target = self._frame + step

        # Stepping past either end holds there rather than wrapping: a scrub
        # that jumps from the last frame to the first reads as a glitch.
        self._stop()
        self._set_frame(max(first, min(last, target)))
        event.accept()

    def _stop(self) -> None:
        self._timer.stop()
        self._rate = 1
        self._transport.set_playing(False)
        self._transport.rate.setText("1×")

    def _edit_key(self, key, modifiers) -> None:
        if key == Qt.Key.Key_I:
            self._set_in(self._frame)
        elif key == Qt.Key.Key_O:
            self._set_out(self._frame)
        elif key == Qt.Key.Key_X:
            self._select_bout(self._frame)
        elif key == Qt.Key.Key_Z:
            if modifiers & Qt.KeyboardModifier.ShiftModifier:
                self._bar.fit()
            else:
                self._bar.zoom_to_selection()
        elif key == Qt.Key.Key_Escape:
            self._bar.clear_selection()
        elif key == Qt.Key.Key_K:
            self._stop()
        else:
            self._shuttle(-1 if key == Qt.Key.Key_J else 1)

    def _set_in(self, frame: int) -> None:
        _first, last = self._bar.frame_bounds()
        selection = self._bar.selection()
        out = selection[1] if selection is not None and selection[1] >= frame else last
        self._bar.set_selection(frame, out)

    def _set_out(self, frame: int) -> None:
        first, _last = self._bar.frame_bounds()
        selection = self._bar.selection()
        start = selection[0] if selection is not None and selection[0] <= frame else first
        self._bar.set_selection(start, frame)

    def _select_bout(self, frame: int) -> None:
        bout = self._view.bout_at(frame) if self._view else None
        if bout is not None:
            self._bar.set_selection(bout[0], bout[1])

    def _shuttle(self, direction: int) -> None:
        """J and L: play backward or forward, doubling on each repeat, up to 8x."""
        if self._view is None:
            return
        if self._timer.isActive() and (self._rate > 0) == (direction > 0):
            self._rate = max(-8, min(8, self._rate * 2))
        else:
            self._rate = direction
        self._transport.rate.setText(f"{self._rate}×")
        if not self._timer.isActive():
            self._timer.start(int(1000 / max(1.0, self._view.fps)))
            self._transport.set_playing(True)

    def _step_frames(self, step: int) -> None:
        if self._view is None:
            return
        first, last = self._bar.frame_bounds()
        self._stop()
        self._set_frame(max(first, min(last, self._frame + step)))

    def _jump(self, *, start: bool) -> None:
        if self._view is None:
            return
        first, last = self._bar.frame_bounds()
        self._stop()
        self._set_frame(first if start else last)

    def _range_title(self) -> str:
        selection = self._bar.selection()
        if selection is None or self._view is None:
            return "No range"
        start, end = selection
        t_in = self._bar.seconds_of_axis(self._bar.axis_of_frame(start))
        t_out = self._bar.seconds_of_axis(self._bar.axis_of_frame(end + 1))
        return f"Range · {format_seconds(t_in)} → {format_seconds(t_out)} · {t_out - t_in:.1f} s"

    def _timeline_menu(self, frame: int) -> QMenu:
        """What right-clicking the lanes offers. Built separately so tests can read it."""
        has_range = self._bar.selection() is not None
        menu = QMenu(self)
        menu.addAction(self._range_title()).setEnabled(False)
        menu.addSeparator()
        menu.addAction(f"Select whole session\t{_select_all_text()}", self._select_all).setEnabled(
            self._view is not None
        )
        menu.addAction("Set In here\tI", lambda: self._set_in(frame))
        menu.addAction("Set Out here\tO", lambda: self._set_out(frame))
        menu.addAction("Select bout under cursor\tX", lambda: self._select_bout(frame))
        writable = self._marker_problem() is None
        menu.addSeparator()
        menu.addAction("Save range as marker…\t⇧M", self._add_range_marker).setEnabled(
            has_range and writable
        )
        menu.addAction("Add marker here\tM", lambda: self._add_point_marker(frame)).setEnabled(
            writable
        )
        menu.addSeparator()
        for text, slot in (
            ("Zoom to range\tZ", self._bar.zoom_to_selection),
            ("Loop range", self._loop_range),
            ("Export range stats…", self._export_window),
            ("Copy range timecode", self._copy_range),
        ):
            menu.addAction(text, slot).setEnabled(has_range)
        menu.addSeparator()
        menu.addAction("Clear range\tEsc", self._bar.clear_selection).setEnabled(has_range)
        return menu

    def _show_timeline_menu(self, global_pos, frame: int) -> None:
        menu = self._timeline_menu(frame)
        menu.exec(global_pos)
        menu.deleteLater()  # parented to the window: one would pile up per right-click

    def _loop_range(self) -> None:
        selection = self._bar.selection()
        if selection is None:
            return
        self._timeline_panel.loop.setChecked(True)
        self._set_frame(selection[0])
        if not self._timer.isActive():
            self._toggle_play()

    def _copy_range(self) -> None:
        selection = self._bar.selection()
        if selection is None or self._view is None:
            return
        fps = self._view.fps or ASSUMED_FPS
        t_in = self._bar.seconds_of_axis(self._bar.axis_of_frame(selection[0]))
        t_out = self._bar.seconds_of_axis(self._bar.axis_of_frame(selection[1] + 1))
        QApplication.clipboard().setText(
            f"{format_timecode(t_in, fps)} - {format_timecode(t_out, fps)}"
        )

    def _show_shortcuts(self) -> None:
        QMessageBox.information(
            self,
            "Keyboard shortcuts",
            "Space  play / pause\n"
            "J  K  L  shuttle back / stop / forward (repeat for 2×, 4×, 8×)\n"
            "← →  one frame   ⇧ ten   ⌘/Ctrl one second\n"
            "Home  End  session start / end\n"
            "[  ]  previous / next bout\n"
            "I  O  set In / Out at the playhead\n"
            "X  select the bout under the playhead\n"
            f"{_select_all_text()}  select the whole session\n"
            "Z  zoom to range    ⇧Z  fit the session\n"
            "Esc  clear the range\n"
            "M  point marker at the playhead    ⇧M  range marker from In/Out\n"
            "↑  ↓  previous / next marker; double-click a marker to edit it\n"
            "⌘/Ctrl-scroll or pinch  zoom    scroll  pan\n"
            "Drag the lanes to select; drag the ruler to scrub.",
        )

    def _set_frame(self, frame: int) -> None:
        self._frame = int(frame)
        self._bar.set_frame(self._frame, follow=self._timer.isActive())
        self._canvas.set_frame(self._frame)
        self._panels.set_frame(self._frame)
        self._canvas.set_hud(self._hud_behavior(), self._hud_chips())
        self._bout_label.setText(self._describe_bout())
        if self._view and self._view.fps:
            seconds = self._bar.seconds_of_axis(self._bar.axis_of_frame(self._frame))
            self._clock.setText(format_timecode(seconds, self._view.fps))
            first, last = self._bar.frame_bounds()
            self._transport.position.setText(f"{self._frame - first:,} / {last - first:,}")

    def _toggle_play(self) -> None:
        if self._timer.isActive():
            self._stop()
        elif self._view is not None:
            # Wall-clock, not frame-locked: a smooth approximate rate reads
            # better in review than a stuttering exact one.
            self._rate = 1
            self._timer.start(int(1000 / max(1.0, self._view.fps)))
            self._transport.set_playing(True)

    def _advance(self) -> None:
        if self._view is None:
            return
        lo, hi = self._bar.frame_bounds()
        selection = self._bar.selection()
        looping = self._timeline_panel.loop.isChecked() and selection is not None
        if looping:
            lo, hi = selection
        target = self._frame + self._rate
        if lo <= target <= hi:
            self._set_frame(target)
        elif looping:
            self._set_frame(lo if self._rate > 0 else hi)
        else:
            # At 8x the last step overshoots; land on the bound, not short of it.
            self._set_frame(max(lo, min(hi, target)))
            self._stop()

    def _hud_behavior(self):
        bout = self._view.bout_at(self._frame) if self._view else None
        if bout is None or not bout[2]:
            return None
        start, _end, label = bout
        seconds_in = (self._frame - start) / (self._view.fps or ASSUMED_FPS)
        return f"{label}  {seconds_in:.2f} s in", behavior_qcolor(label, self._bar.behavior_order())

    def _hud_chips(self) -> list:
        """Every output the rig is driving on this frame, then the pups. Inputs are not a HUD's job."""
        chips = []
        timeline = self._bar.timeline()
        if timeline is not None and self._bar.uses_ms():
            ms = self._bar.axis_of_frame(self._frame)
            for lane in timeline.lanes:
                if lane_role(lane) == "input":
                    continue
                text, active = describe_value(lane, ms)
                if active:
                    label = lane.label if is_binary(lane) else f"{lane.label} {text}"
                    chips.append((label, lane_color(lane)))
        return chips + self._retrieval_chips()

    def _retrieval_chips(self) -> list:
        """The pups carried on this frame and the nose's distance from the nest.

        Also bolds the carried pups' rows on the Retrieval tab, so the table
        and the HUD agree on every frame. Read from the score cache only:
        scrubbing never scores.
        """
        f = self._frame
        r = (
            self._retrievals.get(self._shown)
            if self._has_analysis(ANALYSIS_PUP_RETRIEVAL)
            else None
        )
        if isinstance(r, str) or (r is not None and not 0 <= f < r.n_frames):
            r = None
        carried = (
            []
            if r is None
            else [name for name, p in r.pups.items() if f < len(p.carried) and p.carried[f]]
        )
        self._inspector.retrieval.highlight_carried(set(carried))
        if r is None:
            return []
        chips = [(f"{name} carried", QColor(colors.CARRY)) for name in carried]
        d = r.nose_nest_cm[f]
        if np.isfinite(d):
            # Signed: inside reads as how deep, which "-0.4 cm from" garbles.
            text = "nose in nest" if d <= 0 else f"nose {d:.1f} cm from nest"
            chips.append((text, QColor(colors.NEST)))
        return chips

    def _choose_pose_csv(self) -> None:
        """Point the session at its poses when discovery could not."""
        if self._ethogram_csv is None:
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Pose CSV for this session",
            str(self._ethogram_csv.parent),
            "Pose CSV (*.csv);;All Files (*)",
        )
        if path:
            self._reload_shown(pose_csv=Path(path))

    def _resolution_from_video(self) -> None:
        """Recover the arena size from the source video and keep it."""
        if self._view is None or self._view.pose_path is None:
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Video this session was tracked from",
            str(self._view.source.parent if self._view.source else ""),
            "Video (*.mp4 *.avi *.mov *.mkv);;All Files (*)",
        )
        if not path:
            return
        from glider.vision.pose.dlc import backfill_resolution
        from glider.vision.video_source import video_resolution

        resolution = video_resolution(path)
        if resolution is None:
            QMessageBox.warning(
                self,
                "Arena size",
                f"Could not read a frame size from {Path(path).name}. Check the video plays in a video player, or pick another one.",
            )
            return
        if not backfill_resolution(self._view.pose_path, resolution):
            QMessageBox.warning(
                self,
                "Arena size",
                "Read the video, but could not update the pose sidecar "
                f"({self._view.pose_path.name}). Is it writable?",
            )
            return
        self._reload_shown()

    def _refresh_heatmap_export_state(
        self, grid_tuple: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    ) -> None:
        """Record the grid the overlay was drawn from, and gate the export.

        Enabled only when the canvas actually drew: set_heatmap refuses a grid
        whose peak is <= 0, so the checkbox being on is not enough.
        """
        self._heatmap_grid = grid_tuple
        self._export_heatmap_btn.setEnabled(grid_tuple is not None and self._canvas.has_heatmap())

    def _apply_heatmap(self, *_args) -> None:
        """Bin the selected window, or clear the overlay."""
        selection = self._bar.selection()
        if not self._heatmap_on.isChecked() or self._view is None or selection is None:
            self._canvas.set_heatmap(None)
            self._refresh_heatmap_export_state()
            return
        from glider.analysis.behavior import spatial

        try:
            grid, x_edges, y_edges = spatial.occupancy_grid(
                self._view,
                point=self._body_point(),
                bins=60,
                start_frame=selection[0],
                end_frame=selection[1],
            )
        except spatial.SpatialError as e:
            logger.info("no heatmap for this session: %s", e)
            self._canvas.set_heatmap(None)
            self._refresh_heatmap_export_state()
            return
        self._canvas.set_heatmap(grid)
        self._refresh_heatmap_export_state((grid, x_edges, y_edges))

    def _apply_trail(self, *_args) -> None:
        self._canvas.set_trail(self._trail_s.value(), self._trail_on.isChecked())

    def _select_all(self) -> None:
        if self._view is not None and self._view.n_rows:
            self._bar.set_selection(int(self._view.frames[0]), int(self._view.frames[-1]))

    # ------------------------------------------------------------------
    # markers

    def _open_store(self, path: Path, *, t0: str | None) -> mk.MarkerStore:
        store = mk.MarkerStore(path, t0=t0)
        if store.error is not None:
            # Said once, when the file is first met; the store stays read-only.
            QMessageBox.warning(
                self,
                "Markers",
                f"{store.error}\n\nIts markers cannot be edited, and the file "
                "will not be overwritten.",
            )
        return store

    def _session_folder(self, index: int) -> Path:
        path = Path(self._cohort[index][0])
        return path if path.is_dir() else path.parent

    def _marker_file(self, index: int) -> Path:
        """``<stem>.review_markers.json`` for a video; the folder's file otherwise.

        Several videos share a folder (a retrieval pre and post), so a video's
        markers cannot be the folder's.
        """
        path = Path(self._cohort[index][0])
        if path.is_file() and is_video(path):
            return path.with_name(f"{path.stem}.{mk.SESSION_FILE}").resolve()
        return (self._session_folder(index) / mk.SESSION_FILE).resolve()

    def _session_store(self, index: int | None = None) -> mk.MarkerStore | None:
        """The shown (or given) session's marker file, opened once per cohort."""
        index = self._shown if index is None else index
        if not 0 <= index < len(self._cohort):
            return None
        file = self._marker_file(index)
        store = self._marker_stores.get(file)
        if store is None:
            timeline = self._timeline_at(index)
            # A file saved on another zero opens read-only and says so.
            store = self._open_store(file, t0=mk.t0_of(timeline))
            self._marker_stores[file] = store
        return store

    def _shown_markers(self) -> list:
        """This session's markers and the cohort's, as the timeline draws them."""
        store = self._session_store()
        own = list(store.markers) if store is not None else []
        shared = list(self._cohort_store.markers) if self._cohort_store is not None else []
        return own + shared

    def _store_for(self, scope: str) -> mk.MarkerStore | None:
        return self._cohort_store if scope == "cohort" else self._session_store()

    def _marker_problem(self) -> str | None:
        """Why this session's markers cannot be added to, or None."""
        store = self._session_store()
        if store is None:
            return "Load a session to add markers."
        if store.error is not None:
            return f"{store.path.name} cannot be written, so its markers are read-only."
        return None

    def _publish_markers(self) -> None:
        """Hand the markers to everything that shows them."""
        markers = self._shown_markers()
        self._bar.set_markers(markers)
        rows = [
            MarkerRow(
                id=m.id,
                kind=m.kind,
                name=m.name,
                color=swatch(m.color),
                scope=m.scope,
                time=(
                    f"{format_seconds(m.start_s)} – {format_seconds(m.end_s)}"
                    if m.is_range
                    else format_seconds(m.start_s)
                ),
                duration=f"{m.duration_s:.1f} s" if m.is_range else "",
                note=m.note,
            )
            for m in sorted(markers, key=lambda m: (not m.is_range, m.start_s))
        ]
        self._inspector.set_markers(rows)
        problem = self._marker_problem()
        self._inspector.set_marker_note(problem or "")
        panel = self._timeline_panel
        for button, tip in (
            (panel.marker_btn, "Add a point marker at the playhead  (M)"),
            (panel.range_marker_btn, "Save the In/Out range as a range marker  (⇧M)"),
        ):
            button.setEnabled(problem is None)
            button.setToolTip(problem or tip)
        self._inspector.save_marker_btn.setEnabled(
            problem is None and self._bar.selection() is not None
        )
        self._refresh_inside()
        self._fill_epochs()

    def _refresh_inside(self) -> None:
        """The range markers the selection falls inside, on the range card."""
        if self._bar.selection() is None or self._current_span is None:
            self._inspector.set_inside([])
            return
        start_s, end_s = self._current_span
        eps = 1e-6
        self._inspector.set_inside(
            [
                m.name or "Range"
                for m in self._shown_markers()
                if m.is_range and m.start_s - eps <= start_s and end_s <= m.end_s + eps
            ]
        )

    def _add_point_marker(self, frame: int | None = None) -> None:
        """M: a point marker at the playhead (or where the menu opened), then its editor."""
        problem = self._marker_problem()
        if problem is not None or self._view is None:
            self.statusBar().showMessage(problem or "", 8000)
            return
        marker = mk.Marker(
            "point", self._bar.seconds_of_frame(self._frame if frame is None else frame)
        )
        if self._save_marker(marker):
            self._edit_marker(marker.id)

    def _add_range_marker(self) -> None:
        """⇧M: the In/Out range as a range marker, then its editor."""
        problem = self._marker_problem()
        selection = self._bar.selection()
        if problem is not None or selection is None:
            self.statusBar().showMessage(
                problem or "Set In and Out first (I and O), or drag across the lanes.", 8000
            )
            return
        marker = mk.Marker("range", *(self._current_span or self._span_seconds(*selection)))
        if self._save_marker(marker):
            self._edit_marker(marker.id)

    def _save_marker(self, marker, *, previous_scope: str | None = None) -> bool:
        """Keep ``marker`` in its scope's file, moving it if its scope changed.

        A failed write keeps the markers in memory -- nothing typed is lost --
        and says which file and why.
        """
        store = self._store_for(marker.scope)
        if store is None or not store.writable:
            self.statusBar().showMessage("That marker file cannot be written.", 8000)
            return False
        moving = previous_scope is not None and previous_scope != marker.scope
        old = self._store_for(previous_scope) if moving else None
        store.put(marker)
        # The new file first: the old one gives the marker up only once the
        # new one holds it, so no failed write leaves it in neither.
        try:
            store.save()
        except (OSError, mk.MarkerFileError) as e:
            if moving:
                # Its old file still holds it; holding it here too would show it twice.
                store.markers = [m for m in store.markers if m.id != marker.id]
            QMessageBox.critical(
                self,
                "Markers",
                f"Could not write {store.path}: {e}\n\n"
                + (
                    f"The marker stays in {old.path.name}."
                    if moving and old is not None
                    else "The markers are kept in this window until it closes."
                ),
            )
            self._publish_markers()
            return not moving
        if old is not None and old.writable:
            old.remove(marker.id)
            try:
                old.save()
            except (OSError, mk.MarkerFileError) as e:
                QMessageBox.critical(
                    self,
                    "Markers",
                    f"Could not write {old.path}: {e}\n\n"
                    f"The marker was saved to {store.path.name} but is still in this file.",
                )
        self._publish_markers()
        return True

    def _find_marker(self, marker_id: str):
        return next((m for m in self._shown_markers() if m.id == marker_id), None)

    def _edit_marker(self, marker_id: str, at: QPoint | None = None) -> None:
        """Open the editor on a marker, anchored under it."""
        marker = self._find_marker(marker_id)
        if marker is None:
            return
        store = self._store_for(marker.scope)
        if store is None or not store.writable:
            self.statusBar().showMessage(
                f"{marker.name or 'This marker'} is in a file that cannot be written.", 8000
            )
            return
        cohort = self._cohort_store
        if cohort is None:
            cohort_problem = COHORT_NEEDS_A_FOLDER
        elif not cohort.writable:
            cohort_problem = f"{cohort.path.name} could not be read, so it cannot be added to."
        else:
            cohort_problem = None
        editor = MarkerEditor(
            marker,
            cohort_problem=cohort_problem,
            in_out=self._current_span if self._bar.selection() is not None else None,
            parent=self,
        )
        editor.done.connect(
            lambda edited, scope=marker.scope: self._save_marker(edited, previous_scope=scope)
        )
        editor.deleted.connect(self._delete_marker)
        self._editor = editor
        if at is None:
            x = self._bar.x_of_axis(self._bar.axis_of_seconds(marker.start_s))
            at = self._bar.mapToGlobal(QPoint(int(x), TOP_H))
        editor.popup(at)

    def _delete_marker(self, marker_id: str) -> None:
        marker = self._find_marker(marker_id)
        store = None if marker is None else self._store_for(marker.scope)
        if store is None or not store.writable:
            return
        store.remove(marker_id)
        try:
            store.save()
        except (OSError, mk.MarkerFileError) as e:
            QMessageBox.critical(
                self,
                "Markers",
                describe_failure(
                    f"Could not write {store.path}",
                    e,
                    next_step=WRITE_NEXT_STEP,
                ),
            )
        self._publish_markers()

    def _marker_dragged(self, marker_id: str, start_s: float, end_s) -> None:
        """Keep where a dragged marker landed, or put it back if it cannot be kept."""
        marker = self._find_marker(marker_id)
        if marker is None:
            return
        if not self._save_marker(replace(marker, start_s=start_s, end_s=end_s)):
            self._publish_markers()

    def _go_to_marker(self, marker_id: str) -> None:
        """Seek to a marker; a range is selected too, so its numbers fill."""
        marker = self._find_marker(marker_id)
        if marker is None or self._view is None:
            return
        timeline, fps = self._bar.timeline(), self._bar.fps()
        first, last = self._bar.frame_bounds()
        self._stop()
        self._set_frame(max(first, min(last, mk.frame_at(timeline, fps, marker.start_s))))
        if marker.is_range:
            bounds = self._scored_bounds(self._view)
            frames = (
                None
                if bounds is None
                else mk.frames_in(timeline, fps, marker.start_s, marker.end_s, bounds)
            )
            if frames is not None:
                self._bar.set_selection(*frames)

    def _step_marker(self, direction: int) -> None:
        """Up / down: the playhead to the previous / next marker start."""
        if self._view is None:
            return
        timeline, fps = self._bar.timeline(), self._bar.fps()
        starts = sorted({mk.frame_at(timeline, fps, m.start_s) for m in self._shown_markers()})
        ahead = [f for f in starts if (f > self._frame if direction > 0 else f < self._frame)]
        if not ahead:
            return
        first, last = self._bar.frame_bounds()
        self._stop()
        self._set_frame(max(first, min(last, ahead[0] if direction > 0 else ahead[-1])))

    def _export_markers(self) -> None:
        """Every loaded session's markers and the cohort's, as one CSV."""
        if not self._cohort:
            return
        import pandas as pd

        def record(m, session: str) -> dict:
            return {
                "session": session,
                "scope": m.scope,
                "kind": m.kind,
                "name": m.name,
                "color": m.color,
                "start_s": m.start_s,
                "end_s": m.end_s,
                "duration_s": m.duration_s if m.is_range else None,
                "note": m.note,
                "id": m.id,
            }

        records = [
            record(m, "") for m in (self._cohort_store.markers if self._cohort_store else [])
        ]
        for i, sid in enumerate(self._ids):
            store = self._session_store(i)
            records += [record(m, sid) for m in (store.markers if store else [])]
        default = (self._cohort_root or self._session_folder(self._shown)) / "markers.csv"
        path, _ = QFileDialog.getSaveFileName(
            self, "Export markers", str(default), "CSV Files (*.csv)"
        )
        if not path:
            return
        columns = [
            "session",
            "scope",
            "kind",
            "name",
            "color",
            "start_s",
            "end_s",
            "duration_s",
            "note",
            "id",
        ]
        try:
            pd.DataFrame.from_records(records, columns=columns).to_csv(path, index=False)
        except OSError as e:
            QMessageBox.critical(
                self,
                "Export markers",
                describe_failure(
                    f"Could not write {path}",
                    e,
                    next_step=WRITE_NEXT_STEP,
                ),
            )
            return
        self.statusBar().showMessage(f"Wrote {path}", 10000)

    # ------------------------------------------------------------------
    # the selected range

    def _on_selection(self, start: int, end: int) -> None:
        if self._view is None:
            return
        if not self._switching:
            self._current_span = self._span_seconds(start, end)
        stats = self._view.segment_stats(start, end)
        self._fill_bouts(stats)
        self._fill_movement(stats)
        self._inspector.set_movement_note(self._describe(stats))
        self._fill_epochs()
        self._fill_zones(start, end)
        self._fill_exploration(start, end)
        self._fill_hardware(start, end)
        self._apply_heatmap()
        self._export_window_action.setEnabled(True)
        self._inspector.save_marker_btn.setEnabled(self._marker_problem() is None)
        self._refresh_inside()

    def _on_tab_changed(self, _index: int) -> None:
        """Fill the Epoch table when it is shown; hidden, a drag never pays for it."""
        self._fill_epochs()

    def _on_selection_cleared(self) -> None:
        if not self._switching:
            self._current_span = None
        self._inspector.clear_range()
        self._epoch.clear()
        self._tables.setTabText(self._tables.indexOf(self._epoch), "Epoch table")
        self._fill_epochs()  # the cohort's ranges stay, less the current one
        self._export_window_action.setEnabled(False)
        self._canvas.set_visited(None)
        self._apply_heatmap()

    def _fill_movement(self, stats) -> None:
        fps = self._view.fps or ASSUMED_FPS
        t_in = self._bar.seconds_of_axis(self._bar.axis_of_frame(stats.start_frame))
        t_out = self._bar.seconds_of_axis(self._bar.axis_of_frame(stats.end_frame + 1))
        frames = stats.end_frame - stats.start_frame + 1
        self._inspector.set_range(
            f"IN  {format_timecode(t_in, fps)}    OUT  {format_timecode(t_out, fps)}",
            f"{stats.duration_s:.2f} s · {frames:,} frames",
        )
        if stats.distance_cm is None:
            self._inspector.set_kpis("—", "—", "—")
        else:
            self._inspector.set_kpis(
                f"{stats.distance_cm:.1f}",
                f"{stats.mean_speed_cm_s:.2f}",
                f"{stats.peak_speed_cm_s:.2f}",
            )

    def _fill_hardware(self, start: int, end: int) -> None:
        timeline = self._bar.timeline()
        if timeline is None or not timeline.lanes or not self._bar.uses_ms():
            self._inspector.set_hardware([])
            return
        by_key = {lane.key: lane for lane in timeline.lanes}
        summaries = hardware_in_range(
            timeline.lanes, self._bar.axis_of_frame(start), self._bar.axis_of_frame(end + 1)
        )
        self._inspector.set_hardware(
            [(s.label, describe_summary(s), lane_color(by_key[s.key])) for s in summaries]
        )

    def _draw_zones(self) -> None:
        """Open the zone editor on the frame currently on screen.

        The same editor the live rig uses, seeded with a still instead of a
        camera — zones drawn against the arena the animal was actually in
        beat zones drawn from memory against a blank canvas.
        """
        frame = self._canvas.current_frame()
        if frame is None:
            QMessageBox.warning(
                self,
                "Draw zones",
                "Zones are drawn on a video frame, and no video was found for "
                "this session.\n\nUse “Load zones…” to bring in a "
                "configuration drawn elsewhere.",
            )
            return

        from glider.gui.dialogs.zone_dialog import ZoneDialog
        from glider.vision.zones import ZoneConfiguration

        config = self._zones if self._zones is not None else ZoneConfiguration()
        dialog = ZoneDialog(
            None, config, parent=self, frame=frame, calibration=self._zone_calibration()
        )
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            self._zones = dialog.get_zone_configuration()
        finally:
            dialog.deleteLater()
        self._adopt_zones()

    def _adopt_zones(self) -> None:
        """Show the current zones and re-report the selected range."""
        names = [z.name for z in getattr(self._zones, "zones", [])]
        self._canvas.set_zones(self._zones)
        self._invalidate_cohort_cache()
        self.statusBar().showMessage(f"Zones: {', '.join(names) or '(none defined)'}", 8000)
        selection = self._bar.selection()
        if selection is not None:
            self._on_selection(*selection)
        self._fill_epochs()

    # ------------------------------------------------------------------
    # the arena and its exploration grid

    #: QSettings key for the grid size: a lab scores every cohort on one grid.
    _GRID_KEY = "review/grid_n"

    def _grid_n(self) -> int:
        """Cells a side of the exploration grid; below 2 there is none."""
        n = self._inspector.grid_n.value()
        return n if n >= 2 else 0

    def _on_grid_changed(self, n: int) -> None:
        _settings().setValue(self._GRID_KEY, int(n))
        self._canvas.set_grid(self._grid_n())
        self._invalidate_cohort_cache()
        selection = self._bar.selection()
        if selection is not None:
            self._fill_exploration(*selection)
        self._fill_epochs()

    def _arena_for(self, index: int):
        """``(arena, source)`` for a cohort session, or None; looked up once."""
        if not 0 <= index < len(self._cohort):
            return None
        if index not in self._arenas:
            from glider.analysis.behavior.exploration import find_session_arena

            path, view = self._cohort[index]
            try:
                self._arenas[index] = find_session_arena(path, view)
            except (OSError, ValueError):
                logger.debug("no arena for %s", path, exc_info=True)
                self._arenas[index] = None
        return self._arenas[index]

    def _exploration(self, index: int, start: int, end: int):
        """``(Exploration, None)`` over frames ``[start, end]``, or ``(None, why not)``."""
        from glider.analysis.behavior import exploration, spatial

        n = self._grid_n()
        if not n:
            return None, "Pick a grid size to count the cells entered."
        found = self._arena_for(index)
        if found is None:
            return None, ""  # the Range tab's arena prompt says what to do
        view = self._cohort[index][1]
        try:
            result = exploration.explore(view, found[0], n, start_frame=start, end_frame=end)
        except (spatial.SpatialError, ValueError) as e:
            return None, f"No exploration: {e}."
        return result, None

    def _fill_exploration(self, start: int, end: int) -> None:
        result, why = self._exploration(self._shown, start, end)
        if result is None:
            self._inspector.set_exploration("—", "—", "—", why)
            self._canvas.set_visited(None)
            return
        source = self._arena_for(self._shown)[1]
        self._inspector.set_exploration(
            f"{result.cells_visited} / {result.cells}",
            f"{100.0 * result.fraction:.0f}",
            "—" if result.full_coverage_s is None else f"{result.full_coverage_s:.1f}",
            f"Arena from {source.name}. A cell counts once the body center enters it.",
        )
        self._canvas.set_visited(result.visited)

    def _exploration_columns(self, index: int, start: int, end: int) -> dict:
        """Cells entered and the share explored, for a session with an arena and a grid."""
        result, _why = self._exploration(index, start, end)
        if result is None:
            return {}
        return {
            "grid_n": result.n,
            "cells_entered": result.cells_visited,
            "explored_percent": 100.0 * result.fraction,
            "full_coverage_s": (
                math.nan if result.full_coverage_s is None else result.full_coverage_s
            ),
        }

    def _adopt_arena(self, arena, *, title: str) -> None:
        """Save *arena* beside the shown session and show it."""
        import json

        from glider.analysis.behavior.exploration import arena_file_for

        path = arena_file_for(self._cohort[self._shown][0])
        try:
            path.write_text(json.dumps(arena.to_dict(), indent=2), encoding="utf-8")
        except OSError as e:
            QMessageBox.critical(
                self,
                title,
                describe_failure(
                    f"Could not save the arena to {path}",
                    e,
                    next_step=WRITE_NEXT_STEP,
                ),
            )
            return
        self._arenas[self._shown] = (arena, path)
        self._canvas.set_arena(arena)
        self._inspector.set_has_arena(True)
        self._canvas.set_grid(self._grid_n())
        self._invalidate_cohort_cache()
        self.statusBar().showMessage(f"Arena saved to {path}", 8000)
        selection = self._bar.selection()
        if selection is not None:
            self._fill_exploration(*selection)
        self._fill_epochs()
        # Panels were told the arena when the session was shown; one drawn
        # since must reach them too, or a plugin scaling by it (the 3-D lift's
        # px/cm) kept computing with no arena, or the one it replaced.
        self._publish_panels(*self._cohort[self._shown])

    def _draw_arena(self) -> None:
        """Outline the shown session's floor on the frame on screen, and save it."""
        if self._view is None:
            return
        frame = self._canvas.current_frame()
        if frame is None:
            QMessageBox.warning(
                self,
                "Draw arena",
                "The arena is drawn on a video frame, and no video was found for "
                "this session.\n\nUse “Load arena…” to bring in one drawn elsewhere.",
            )
            return
        from glider.gui.dialogs.arena_dialog import ArenaDialog

        dialog = ArenaDialog(frame, title=self._ids[self._shown], parent=self)
        try:
            found = self._arena_for(self._shown)
            if found is not None:
                dialog.set_arena(found[0])
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            arena = dialog.calibration()
        finally:
            dialog.deleteLater()
        if arena is not None:
            self._adopt_arena(arena, title="Draw arena")

    def _load_arena(self) -> None:
        """Use an arena file drawn elsewhere for the shown session."""
        if self._view is None:
            return
        from glider.analysis.behavior.exploration import read_arena

        path, _ = QFileDialog.getOpenFileName(
            self, "Load arena", str(self._session_folder(self._shown)), "Arena files (*.json)"
        )
        if not path:
            return
        arena = read_arena(path)
        if arena is None:
            QMessageBox.critical(
                self,
                "Load arena",
                f"{Path(path).name} is not a readable arena file. "
                "Pick an arena file saved by GLIDER.",
            )
            return
        self._adopt_arena(arena, title="Load arena")

    def _clear_zones(self) -> None:
        self._zones = None
        self._adopt_zones()

    def _load_zones(self) -> None:
        """Load a zone configuration and re-report the current window."""
        from glider.analysis.behavior.spatial import SpatialError, load_zones

        path, _ = QFileDialog.getOpenFileName(
            self, "Zone configuration", "", "Zone files (*.json);;All Files (*)"
        )
        if not path:
            return
        try:
            self._zones = load_zones(path)
        except SpatialError as e:
            QMessageBox.critical(
                self,
                "Load zones",
                describe_failure(
                    f"Could not load zones from {Path(path).name}",
                    str(e),
                    next_step="Pick a zone file saved by GLIDER's zone editor.",
                ),
            )
            return
        self._adopt_zones()

    def zone_rows(self, start: int, end: int, view=None):
        """Per-zone occupancy for a window, or an empty frame without zones."""
        import pandas as pd

        from glider.analysis.behavior.spatial import SpatialError, zone_occupancy

        target = view if view is not None else self._view
        if self._zones is None or target is None:
            return pd.DataFrame()
        try:
            return zone_occupancy(
                target,
                self._zones,
                point=self._body_point(target),
                start_frame=start,
                end_frame=end,
            )
        except SpatialError as e:
            logger.info("no zone occupancy for this session: %s", e)
            return pd.DataFrame()

    def _fill_zones(self, start: int, end: int) -> None:
        rows = self.zone_rows(start, end)
        self._zone_table.setRowCount(len(rows))
        for r, (_, row) in enumerate(rows.iterrows()):
            latency = row["latency_s"]
            values = [
                str(row["zone"]),
                f"{row['total_s']:.2f}",
                f"{100 * row['fraction']:.1f}%",
                str(int(row["n_entries"])),
                f"{row['mean_bout_s']:.2f}",
                "never" if latency != latency else f"{latency:.2f}",
            ]
            for c, value in enumerate(values):
                item = QTableWidgetItem(value) if c == 0 else _measure_item(value)
                self._zone_table.setItem(r, c, item)
        # The inspector's tables are Fixed-height and must track their rows.
        self._zone_table.setMaximumHeight(self._zone_table.sizeHint().height())
        self._inspector.set_zone_count(len(rows))

    def _invalidate_cohort_cache(self) -> None:
        self._cohort_cache = {}

    def _timeline_at(self, index: int):
        return self._timelines[index] if 0 <= index < len(self._timelines) else None

    @staticmethod
    def _scored_bounds(view) -> tuple[int, int] | None:
        """The frames a session has rows for: what any range is clipped to."""
        if view is None or not view.n_rows:
            return None
        return int(view.frames[0]), int(view.frames[-1])

    def _span_seconds(self, start: int, end: int) -> tuple[float, float]:
        """The shown session's frames ``[start, end]`` as ``[start_s, end_s)``.

        Read from the timeline widget's own session, so it is right even in
        the middle of a switch, before the window's indices have moved on.
        """
        timeline, fps = self._bar.timeline(), self._bar.fps()
        return mk.seconds_at(timeline, fps, start), mk.seconds_at(timeline, fps, end + 1)

    def cohort_rows(self, start: int, end: int) -> list[dict]:
        """The shown session's frames ``[start, end]``, as a range, per session."""
        if self._view is None:
            return []
        return self.range_rows(*self._span_seconds(start, end))

    def range_rows(self, start_s: float, end_s: float) -> list[dict]:
        """``[start_s, end_s)`` on each session's own zero, one row per session.

        The time rule (:mod:`glider.analysis.markers`): seconds from flow start
        where a session has one, from its first video frame otherwise, turned
        into *that* session's frames. "Minutes two to seven" then means the
        same stretch of each animal's protocol whatever its frame rate or
        however long its rig ran before flow start. A range past a session's
        end is clipped to it; one wholly outside gives a row that says so.

        Cached on the range and the zones: switching which session is shown
        changes nothing here, and recomputing thirty sessions -- each a pass
        over 45,000 frames -- to redraw a table that did not change made
        flicking between animals feel like the app had hung.
        """
        key = (round(float(start_s), 6), round(float(end_s), 6), id(self._zones), len(self._cohort))
        cached = self._cohort_cache.get(key)
        if cached is not None:
            return cached
        if self._has_analysis(ANALYSIS_PUP_RETRIEVAL):
            self._score_cohort()  # each row's retrieval columns need its score
        rows = [self._session_row(i, start_s, end_s) for i in range(len(self._cohort))]
        # An animal that never showed a behavior in the range showed it for
        # 0 s: a measurement, not a gap.
        states = sorted({s for row in rows for s in row.get("_states", ())})
        for row in rows:
            if not row.get("outside"):
                for state in states:
                    row.setdefault(f"{state}_s", 0.0)
                    row.setdefault(f"{state}_bouts", 0)
        # ponytail: cleared wholesale past 64 ranges; an LRU if dragging
        # with the epoch table open ever shows up in a profile.
        if len(self._cohort_cache) >= 64:
            self._cohort_cache = {}
        self._cohort_cache[key] = rows
        return rows

    def _session_row(self, index: int, start_s: float, end_s: float) -> dict:
        """One session's numbers over ``[start_s, end_s)`` on its own zero."""
        _path, view = self._cohort[index]
        timeline = self._timeline_at(index)
        base = {
            "session": self._ids[index],
            "group": self._groups[index] if index < len(self._groups) else "",
            "t0": mk.t0_of(timeline),
        }
        bounds = self._scored_bounds(view)
        frames = (
            None if bounds is None else mk.frames_in(timeline, view.fps, start_s, end_s, bounds)
        )
        if frames is None:
            return {**base, "outside": True, "start_s": start_s, "end_s": end_s}
        start, end = frames
        stats = view.segment_stats(start, end)
        scored = [lab for lab in view.labels if lab]
        top = ""
        if not stats.bouts.empty:
            top = str(stats.bouts.iloc[0]["state"])
        # Freezing and darting are ordinary states of `bouts` now, so they are
        # read from there rather than from a parallel table.
        by_state = stats.bouts.set_index("state") if not stats.bouts.empty else None

        def total(state, table=by_state):
            if table is None or state not in table.index:
                return 0.0
            return float(table.loc[state, "total_s"])

        return {
            **base,
            "start_frame": start,
            "end_frame": end,
            "start_s": mk.seconds_at(timeline, view.fps, start),
            "end_s": mk.seconds_at(timeline, view.fps, end + 1),
            "scored_rows": len(scored),
            "duration_s": stats.duration_s,
            "distance_cm": stats.distance_cm,
            "mean_cm_s": stats.mean_speed_cm_s,
            "peak_cm_s": stats.peak_speed_cm_s,
            "freezing_s": total("freezing"),
            "darting_s": total("darting"),
            # Exported alongside the durations they explain: a table of
            # freezing seconds is not interpretable without the line that was
            # drawn to produce it.
            "freeze_threshold_cm_s": view.applied_freeze_cm_s,
            "dart_threshold_cm_s": view.applied_dart_cm_s,
            "freeze_threshold_px_frame": view.applied_freeze_px,
            "dart_threshold_px_frame": view.applied_dart_px,
            "duration_min": stats.duration_s / 60.0,
            # What this window alone would give, as the Selected-window panel
            # reports it -- distinct from the applied thresholds above, which
            # are what actually produced the labels. The unit varies per
            # session (cm/s with a pixel scale, px/frame without), so it
            # travels in its own column rather than being baked into these
            # names.
            "window_freeze_threshold": stats.freeze_threshold,
            "window_dart_threshold": stats.dart_threshold,
            "window_threshold_unit": stats.threshold_unit,
            "top_behavior": top,
            "_states": tuple(str(s) for s in stats.bouts["state"] if s),
            **{
                f"{state}_s": float(seconds)
                for state, seconds in zip(stats.bouts["state"], stats.bouts["total_s"], strict=True)
            },
            **{f"{state}_bouts": n for state, n in view.bout_onsets(start, end).items()},
            **self._zone_columns(start, end, view),
            **self._exploration_columns(index, start, end),
            **self._hardware_columns(timeline, view.fps, start, end),
            **self._retrieval_columns(index, start, end),
            **self._range_metrics.columns(view, start, end),
        }

    def _retrieval_columns(self, index: int, start: int, end: int) -> dict:
        """Pups retrieved, dam in nest and nose to nest over frames ``[start, end]``.

        Only for a scored pup session under a pup-retrieval preset; any other
        row has no such keys, so the epoch table offers them only when some
        session can answer.
        """
        if not self._has_analysis(ANALYSIS_PUP_RETRIEVAL) or self._cohort[index][1].pups is None:
            return {}
        result = self._retrieval_for(index)
        return {} if result is None else range_values(result, start, end + 1)

    @staticmethod
    def _hardware_columns(timeline, fps: float, start: int, end: int) -> dict:
        """Seconds on per device, flattened onto a session row; 0 for an idle one."""
        if not mk.uses_ms(timeline) or not timeline.lanes:
            return {}
        start_ms = mk.seconds_at(timeline, fps, start) * 1000.0
        end_ms = mk.seconds_at(timeline, fps, end + 1) * 1000.0
        on = {s.key: s.on_ms for s in hardware_in_range(timeline.lanes, start_ms, end_ms)}
        names = [lane.label.replace(" ", "_") for lane in timeline.lanes]
        columns = {
            f"hw_{name}_on_s": on.get(lane.key, 0.0) / 1000.0
            for name, lane in zip(names, timeline.lanes, strict=True)
        }
        return {**columns, "_devices": tuple(names)}

    def _zone_columns(self, start: int, end: int, view) -> dict:
        """Time, fraction and entries per zone, flattened onto a session row.

        Flat columns rather than a nested table because this is what gets
        exported and pasted into a statistics package: one row per animal,
        one column per measure.
        """
        zones = self.zone_rows(start, end, view)
        if zones.empty:
            return {}
        out: dict[str, float] = {}
        for _, row in zones.iterrows():
            zone = str(row["zone"]).replace(" ", "_")
            out[f"zone_{zone}_s"] = float(row["total_s"])
            out[f"zone_{zone}_frac"] = float(row["fraction"])
            out[f"zone_{zone}_entries"] = int(row["n_entries"])
            out[f"zone_{zone}_latency_s"] = float(row["latency_s"])
        out["_zones"] = tuple(str(z).replace(" ", "_") for z in zones["zone"])
        return out

    @staticmethod
    def _threshold_text(row: dict, side: str) -> str:
        """A cut-off in cm/s, falling back to px/frame (see :func:`epochs.threshold_text`)."""
        return threshold_text(row, side)

    def _export_window(self) -> None:
        """Write the per-session window table to CSV."""
        selection = self._bar.selection()
        if selection is None or not self._cohort:
            return
        default = self._cohort[0][0].parent.parent / "window_summary.csv"
        path, _ = QFileDialog.getSaveFileName(
            self, "Export window summary", str(default), "CSV Files (*.csv)"
        )
        if not path:
            return
        import pandas as pd

        frame = pd.DataFrame(
            self.range_rows(*(self._current_span or self._span_seconds(*selection)))
        )
        # Tuples for the window's own use, and the outside flag (an outside
        # session's empty cells already say it), are not measurements.
        frame = frame[[c for c in frame.columns if not str(c).startswith("_") and c != "outside"]]
        try:
            frame.to_csv(path, index=False, encoding=_EXCEL_CSV)
        except OSError as e:
            QMessageBox.critical(
                self,
                "Export window",
                describe_failure(
                    f"Could not write {path}",
                    e,
                    next_step=WRITE_NEXT_STEP,
                ),
            )
            return
        self.statusBar().showMessage(f"Wrote {path}", 10000)

    def _scored_for_export(self, title: str):
        """Ask for a folder; then it, each scored pup session by index, and what was skipped.

        None when the dialog is canceled or nothing is scored. A session with
        no pups is not a retrieval session and is left out silently; one that
        has pups but no score is named in the status line with its reason.
        """
        folder = QFileDialog.getExistingDirectory(self, f"Export {title.lower()}")
        if not folder:
            return None
        self._score_cohort()
        scored, skipped = [], []
        for index, (_path, view) in enumerate(self._cohort):
            if view.pups is None:
                continue
            result = self._retrieval_for(index)
            if result is None:
                skipped.append(f"{self._ids[index]} ({self._retrievals[index]})")
            else:
                scored.append((index, result))
        if not scored:
            QMessageBox.information(self, title, "No session is scored yet.\n" + "\n".join(skipped))
            return None
        return Path(folder), scored, f"; skipped {', '.join(skipped)}" if skipped else ""

    def _export_retrieval(self) -> None:
        """``retrieval.csv``, a row per pup per session; ``retrieval_litter.csv``, one per session."""
        picked = self._scored_for_export("Retrieval tables")
        if picked is None:
            return
        folder, scored, note = picked
        import pandas as pd

        pups, litters = [], []
        for index, result in scored:
            state = self._state(index)
            kw = {
                "session_id": self._ids[index],
                "group": self._groups[index] if index < len(self._groups) else "",
                # The scale it was scored with: the setup's, else the calibration.
                "setup": _with_scale(state.setup, self._cohort[index][1]),
                "protocol": state.protocol,
            }
            pups += pup_rows(result, **kw)
            litters.append(litter_row(result, **kw))
        try:
            pd.DataFrame(pups).to_csv(folder / "retrieval.csv", index=False)
            pd.DataFrame(litters).to_csv(folder / "retrieval_litter.csv", index=False)
        except OSError as e:
            QMessageBox.critical(
                self,
                "Retrieval tables",
                describe_failure(
                    f"Could not write to {folder}",
                    e,
                    next_step=WRITE_NEXT_STEP,
                ),
            )
            return
        self.statusBar().showMessage(
            f"Wrote retrieval.csv and retrieval_litter.csv to {folder}{note}", 10000
        )

    def _export_nest_distance(self) -> None:
        """``<stem>_nest_distance.csv`` per scored session: every frame, the nose and each pup."""
        picked = self._scored_for_export("Nest distance per frame")
        if picked is None:
            return
        folder, scored, note = picked
        # run_a/m01.avi and run_b/m01.avi share a stem, and M01 is m01 to APFS
        # and NTFS: the first scored session keeps its stem, a later one takes
        # the first " (n)" not yet written in this export -- checked casefolded
        # and against generated names too, which _unique does not do.
        taken: set[str] = set()
        try:
            for index, result in scored:
                stem = name = self._cohort[index][0].stem
                n = 1
                while name.casefold() in taken:
                    n += 1
                    name = f"{stem} ({n})"
                taken.add(name.casefold())
                nest_distance_frame(result).to_csv(
                    folder / f"{name}_nest_distance.csv", index=False
                )
        except OSError as e:
            QMessageBox.critical(
                self,
                "Nest distance",
                describe_failure(
                    f"Could not write to {folder}",
                    e,
                    next_step=WRITE_NEXT_STEP,
                ),
            )
            return
        self.statusBar().showMessage(
            f"Wrote {len(scored)} nest distance file(s) to {folder}{note}", 10000
        )

    def _epochs(self) -> list[Epoch]:
        """The cohort's range markers in time order, then the current range.

        Current range is added whenever `_current_span` is set, not only when
        the shown animal has a selection: a switch to an animal the range
        doesn't reach clears only that animal's *selection* (see
        `_show_session`), and gating on the selection would make the whole
        column vanish while viewing that animal, instead of showing it as an
        outside row.
        """
        store = self._cohort_store
        ranges = sorted(
            (m for m in (store.markers if store is not None else []) if m.is_range),
            key=lambda m: (m.start_s, m.end_s),
        )
        # Seeded with "Current range" so a user's own marker of that name is
        # the one renumbered -- the actual Current range epoch below always
        # keeps the literal name, to agree with tidy_frame's own uniquing.
        seen: Counter = Counter({"Current range": 1})
        epochs = []
        for m in ranges:
            base = m.name or "Range"
            seen[base] += 1
            name = base if seen[base] == 1 else f"{base} ({seen[base]})"
            epochs.append(Epoch(m.id, name, m.start_s, m.end_s, m.color))
        if self._current_span is not None:
            epochs.append(Epoch(CURRENT, "Current range", *self._current_span))
        return epochs

    def _epoch_sessions(self) -> list[EpochSession]:
        return [
            EpochSession(i, sid, group)
            for i, (sid, group) in enumerate(zip(self._ids, self._groups, strict=True))
        ]

    def _fill_epochs(self) -> None:
        """Compute and show the Epoch table -- only while it is on screen."""
        if not self._cohort or self._tables.currentWidget() is not self._epoch:
            return
        epochs = self._epochs()
        rows = _zero_fill_across_epochs(
            {e.key: self.range_rows(e.start_s, e.end_s) for e in epochs}
        )
        catalog = metric_catalog(r for block in rows.values() for r in block)
        self._epoch.set_data(epochs, self._epoch_sessions(), rows, catalog)
        self._epoch.set_shown(self._shown)
        count = self._epoch.session_count()
        self._tables.setTabText(
            self._tables.indexOf(self._epoch), f"Epoch table ({count})" if count else "Epoch table"
        )

    def _open_from_epochs(self, index: int) -> None:
        """Double-click: that animal, on the timeline, to see why a number looks odd."""
        self._pool.select(index)
        self._tables.setCurrentIndex(0)

    def _export_epochs(self, shape: str) -> None:
        """The epoch table as on screen -- its epochs and metrics -- tidy or wide."""
        if not self._cohort:
            return
        epochs = self._epoch.visible(self._epochs())
        rows = _zero_fill_across_epochs(
            {e.key: self.range_rows(e.start_s, e.end_s) for e in epochs}
        )
        catalog = metric_catalog(r for block in rows.values() for r in block)
        metrics = self._epoch.metric_keys(catalog)
        if not epochs or not metrics:
            QMessageBox.information(
                self,
                "Export epoch table",
                "Nothing to export yet: save a range marker for the whole cohort, "
                "or select a range.",
            )
            return
        tidy = tidy_frame(epochs, rows, metrics)
        frame = tidy if shape == "tidy" else wide_frame(tidy, metrics)
        root = self._cohort_root or self._session_folder(max(0, self._shown))
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export epoch table",
            str(root / f"epoch_table_{shape}.csv"),
            "CSV Files (*.csv)",
        )
        if not path:
            return
        try:
            frame.to_csv(path, index=False, encoding=_EXCEL_CSV)
        except OSError as e:
            QMessageBox.critical(
                self,
                "Export epoch table",
                describe_failure(
                    f"Could not write {path}",
                    e,
                    next_step=WRITE_NEXT_STEP,
                ),
            )
            return
        self.statusBar().showMessage(f"Wrote {path}", 10000)

    def _cohort_span(self) -> tuple[float, float] | None:
        """Seconds from the earliest scored frame to the end of the latest, cohort-wide.

        Each session on its own zero (see :meth:`range_rows`), so the span is
        what a range would have to cover to reach every frame of every animal.
        """
        spans = []
        for index, (_path, view) in enumerate(self._cohort):
            bounds = self._scored_bounds(view)
            if bounds is None:
                continue
            timeline = self._timeline_at(index)
            spans.append(
                (
                    mk.seconds_at(timeline, view.fps, bounds[0]),
                    mk.seconds_at(timeline, view.fps, bounds[1] + 1),
                )
            )
        if not spans:
            return None
        return min(s for s, _ in spans), max(e for _, e in spans)

    def _run_bins_dialog(self, minutes: float, *, has_selection: bool):
        """``(bin_s, whole_session, shape)`` as chosen, or None if canceled.

        ``shape`` is ``"tidy"``, ``"wide"``, or ``"sheets"`` for a workbook
        with a sheet per measure; the tick is remembered.
        """
        from glider.gui.review.time_bins_dialog import SHEETS, TimeBinsDialog

        settings = _settings()
        per_sheet = str(settings.value("review/bin_sheets", "false")).lower() == "true"
        dialog = TimeBinsDialog(
            minutes, has_selection=has_selection, per_sheet=per_sheet, parent=self
        )
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return None
            shape = dialog.layout_shape()
            settings.setValue("review/bin_sheets", "true" if shape == SHEETS else "false")
            return dialog.bin_seconds(), dialog.whole_session(), shape
        finally:
            dialog.deleteLater()

    def bin_frame(self, start_s: float, end_s: float, bin_s: float, shape: str):
        """Every metric over consecutive ``bin_s`` bins of ``[start_s, end_s)``.

        The epoch table's arithmetic with bins as the epochs: tidy is a row per
        session per bin, wide a row per session with ``<bin>__<metric>``
        columns. Every metric the cohort can answer goes in, as the range
        stats export writes every column rather than the table's picks.
        """
        bins = time_bins(start_s, end_s, bin_s)
        if not bins:
            return None
        rows = _zero_fill_across_epochs({b.key: self.range_rows(b.start_s, b.end_s) for b in bins})
        rows = self._cumulative_exploration(rows)
        catalog = metric_catalog(r for block in rows.values() for r in block)
        metrics = [m.key for m in catalog]
        tidy = tidy_frame(bins, rows, metrics).rename(columns=_CUMULATIVE_KEYS)
        catalog = [_cumulative_metric(m) for m in catalog]
        metrics = [m.key for m in catalog]
        if shape == "sheets":
            return self._bin_workbook(bins, tidy, catalog)
        if shape == "wide":
            return wide_frame(tidy, metrics)
        edges = {b.name: (b.start_s, b.end_s) for b in bins}
        tidy = tidy.rename(columns={"range": "bin"})
        tidy.insert(3, "bin_start_s", [edges[name][0] for name in tidy["bin"]])
        tidy.insert(4, "bin_end_s", [edges[name][1] for name in tidy["bin"]])
        return tidy

    def _cumulative_exploration(self, rows_by_bin: dict[str, list[dict]]) -> dict[str, list[dict]]:
        """Cells entered and explored % from the first bin's start to each bin's end.

        Coverage only grows, so per bin it reads as "how much of the arena has
        the animal seen so far". Bins arrive in time order; the cached range
        rows are copied, not changed, so the epoch table keeps per-range values.
        """
        first: dict[int, int] = {}
        out = {}
        for key, block in rows_by_bin.items():
            new = []
            for index, row in enumerate(block):
                if row.get("outside") or "explored_percent" not in row:
                    new.append(row)
                    continue
                start = first.setdefault(index, row["start_frame"])
                result, _why = self._exploration(index, start, row["end_frame"])
                if result is not None:
                    row = {
                        **row,
                        "cells_entered": result.cells_visited,
                        "explored_percent": 100.0 * result.fraction,
                    }
                new.append(row)
            out[key] = new
        return out

    @staticmethod
    def _bin_workbook(bins, tidy, catalog) -> dict:
        """Sheet name -> table: a sheet per measure, then what the bins and sheets are."""
        import pandas as pd

        sheets = metric_sheets(tidy, catalog, reserved=("Bins", "Measures"))
        measures = pd.DataFrame(
            {
                "sheet": [name for name, _, _ in sheets],
                "measure": [metric.label for _, metric, _ in sheets],
                "column": [metric.key for _, metric, _ in sheets],
            }
        )
        about = pd.DataFrame(
            {
                "bin": [b.name for b in bins],
                "start_s": [b.start_s for b in bins],
                "end_s": [b.end_s for b in bins],
            }
        )
        return {name: table for name, _, table in sheets} | {"Bins": about, "Measures": measures}

    def _export_bins(self) -> None:
        """The cohort cut into fixed-width time bins: every metric, per bin."""
        if not self._cohort:
            return
        settings = _settings()
        try:
            minutes = float(settings.value("review/bin_minutes", 1.0))
        except (TypeError, ValueError):
            minutes = 1.0
        picked = self._run_bins_dialog(minutes, has_selection=self._current_span is not None)
        if picked is None:
            return
        bin_s, whole, shape = picked
        settings.setValue("review/bin_minutes", bin_s / 60.0)
        span = self._cohort_span() if whole else self._current_span
        if span is None:
            QMessageBox.information(
                self, "Export time bins", "Nothing to export: no session has scored frames."
            )
            return
        start_s, end_s = span
        if whole:
            # From zero (flow start), or earlier for frames before it, on a
            # bin edge so every bin is whole but the last.
            start_s = math.floor(min(0.0, start_s) / bin_s) * bin_s
        root = self._cohort_root or self._session_folder(max(0, self._shown))
        workbook = shape == "sheets"
        suffix, kind = (
            (".xlsx", "Excel Workbook (*.xlsx)") if workbook else (".csv", "CSV Files (*.csv)")
        )
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export time bins",
            str(root / f"time_bins_{bin_s / 60.0:g}min_{shape}{suffix}"),
            kind,
        )
        if not path:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            frame = self.bin_frame(start_s, end_s, bin_s, shape)
        finally:
            QApplication.restoreOverrideCursor()
        if frame is None:
            QMessageBox.information(self, "Export time bins", "The span holds no whole frame.")
            return
        try:
            if workbook:
                _write_workbook(Path(path), frame)
            else:
                frame.to_csv(path, index=False, encoding=_EXCEL_CSV)
        except ImportError:
            QMessageBox.critical(
                self,
                "Export time bins",
                "Writing Excel workbooks needs openpyxl, which is not installed.\n\n"
                "Install it (pip install openpyxl), or untick one sheet per measure.",
            )
            return
        except OSError as e:
            QMessageBox.critical(
                self,
                "Export time bins",
                describe_failure(
                    f"Could not write {path}",
                    e,
                    next_step=WRITE_NEXT_STEP,
                ),
            )
            return
        self.statusBar().showMessage(f"Wrote {path}", 10000)

    def _export_heatmap(self) -> None:
        """Write the heatmap on screen as a PNG figure plus a CSV of its grid."""
        selection = self._bar.selection()
        if self._heatmap_grid is None or selection is None or self._ethogram_csv is None:
            return
        start, end = selection
        # Named from the session on screen, not the cohort root: _export_window
        # uses self._cohort[0][0], which is the *first* session and the wrong
        # answer whenever a later one is displayed.
        session_dir = (
            self._ethogram_csv if self._ethogram_csv.is_dir() else self._ethogram_csv.parent
        )
        default = session_dir / f"{session_dir.name}_heatmap_{start}-{end}.png"
        path, _ = QFileDialog.getSaveFileName(
            self, "Export heatmap", str(default), "PNG Files (*.png)"
        )
        if not path:
            return

        from glider.analysis.behavior.spatial import describe_point, write_occupancy_export

        grid, x_edges, y_edges = self._heatmap_grid
        try:
            png_path, csv_path = write_occupancy_export(
                grid,
                x_edges,
                y_edges,
                Path(path),
                title=(
                    f"{session_dir.name}  frames {start}-{end}  "
                    f"({describe_point(self._body_point())})"
                ),
            )
        except (OSError, ValueError) as e:
            QMessageBox.critical(
                self,
                "Export heatmap",
                describe_failure(
                    f"Could not write {path}",
                    e,
                    next_step=WRITE_NEXT_STEP,
                ),
            )
            return
        wrote = str(csv_path) if png_path is None else f"{png_path} and {csv_path.name}"
        note = "" if png_path is not None else " (no figure: matplotlib is not installed)"
        self.statusBar().showMessage(f"Wrote {wrote}{note}", 10000)

    def _export_frame(self) -> None:
        """Save the frame on screen, with the overlays that are switched on, as a PNG."""
        image = self._canvas.render_frame()
        if image is None:
            QMessageBox.information(
                self, "Export frame", "Open a session with a video or poses first."
            )
            return
        frame = self._canvas.frame
        if self._ethogram_csv is not None:
            session_dir = (
                self._ethogram_csv if self._ethogram_csv.is_dir() else self._ethogram_csv.parent
            )
            default = str(session_dir / f"{session_dir.name}_frame{frame}.png")
        else:
            default = f"frame{frame}.png"
        path, _ = QFileDialog.getSaveFileName(self, "Export frame", default, "PNG Files (*.png)")
        if not path:
            return
        if not image.save(path, "PNG"):
            QMessageBox.critical(
                self, "Export frame", f"Could not write {path}.\n\n{WRITE_NEXT_STEP}"
            )
            return
        self.statusBar().showMessage(f"Wrote {path}", 10000)

    def _describe(self, stats) -> str:
        span = (
            f"{stats.start_frame}–{stats.end_frame}  "
            f"({stats.duration_s / 60:.2f} min, {stats.duration_s:.1f} s)"
        )
        if stats.distance_cm is None:
            movement = "distance unavailable (no calibration for this session)"
        else:
            movement = (
                f"{stats.distance_cm:.1f} cm traveled, "
                f"mean {stats.mean_speed_cm_s:.2f} cm/s, peak {stats.peak_speed_cm_s:.2f} cm/s"
            )
        if stats.freeze_threshold is None:
            thresholds = "thresholds unavailable (no poses)"
        else:
            thresholds = (
                f"this window alone would give freeze {stats.freeze_threshold:.3f} / "
                f"dart {stats.dart_threshold:.3f} {stats.threshold_unit} "
                "— shown for comparison; the loaded labels are unchanged"
            )
        return f"Frames {span}\n{movement}\n{thresholds}"

    def _fill_bouts(self, stats) -> None:
        rows = stats.bouts
        self._bouts.setRowCount(len(rows))
        # The bar's own pooled order, not one re-derived from the ethogram
        # alone -- so a row's chip really is that row's stripe. With a
        # tracking lane in the timeline the two orders differ, and the table
        # and the bar directly above it then disagreed on every color.
        order = self._bar.behavior_order()
        for r, (_, row) in enumerate(rows.iterrows()):
            values = [
                str(row["state"] or "(unscored)"),
                str(int(row["n_bouts"])),
                f"{row['total_s']:.2f}",
                f"{100 * row['fraction']:.1f}%",
                f"{row['mean_s']:.2f}",
                f"{row['median_s']:.2f}",
            ]
            tip = f"Mean bout {values[4]} s · median {values[5]} s"
            for c, value in enumerate(values):
                item = _behavior_item(value, order) if c == 0 else _measure_item(value)
                item.setToolTip(tip)
                self._bouts.setItem(r, c, item)
        # The inspector's tables are Fixed-height and must track their rows.
        self._bouts.setMaximumHeight(self._bouts.sizeHint().height())

    def closeEvent(self, event):  # noqa: N802 - Qt override
        self._save_layout()
        self._timer.stop()
        self._canvas._close_reader()
        super().closeEvent(event)


__all__ = [
    "AnalysisWindow",
    "KeypointCanvas",
    "behavior_order",
    "behavior_qcolor",
]

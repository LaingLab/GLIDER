"""
Main Window - The primary PySide6 window for GLIDER.

Thin coordinator that manages the high-level layout, view switching,
and signal wiring between extracted panel components.
"""

import asyncio
import json
import logging
import re
import sys
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QEvent, QSettings, Qt, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDockWidget,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QStatusBar,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from glider.core import presets
from glider.core.config import get_config
from glider.core.error_text import (
    CONNECT_NEXT_STEP,
    describe_connect_failures,
    describe_failure,
)
from glider.gui import autosave
from glider.gui.commands import UndoStack
from glider.gui.device_status import link_status_text, link_strip_state
from glider.gui.dialogs.camera_settings_dialog import CameraSettingsDialog
from glider.gui.dialogs.experiment_dialog import ExperimentDialog
from glider.gui.dialogs.help_dialog import HelpDialog
from glider.gui.dialogs.subject_dialog import SubjectDialog
from glider.gui.dialogs.zone_dialog import ZoneDialog
from glider.gui.node_graph.graph_view import NodeGraphView
from glider.gui.panels.camera_panel import CameraPanel
from glider.gui.panels.device_control_panel import DeviceControlPanel
from glider.gui.panels.experiment_page import ExperimentPage
from glider.gui.panels.hardware_panel import HardwarePanel
from glider.gui.panels.node_editor_controller import NodeEditorController, node_category_for_type
from glider.gui.panels.node_library_panel import NodeLibraryPanel
from glider.gui.panels.tools_page import ToolCard, ToolsPage
from glider.gui.runner.finger_scroll import FingerScroll
from glider.gui.runner.notice_bar import NoticeBar
from glider.gui.runner.pi_dashboard import PiDashboard
from glider.gui.runner.readiness import compute_readiness
from glider.gui.shell import (
    AppShell,
    Command,
    CommandPalette,
    LandingPage,
    ShellTabBar,
    StatusStrip,
    commands_from_menus,
    fit_window_to_screen,
    menu_actions,
    remember_experiment,
)
from glider.gui.shell.external_change import ExperimentFileWatcher, ExternalChangeBar
from glider.gui.styles import colors
from glider.gui.view_manager import ViewManager, ViewMode
from glider.hal.base_board import BoardConnectionState
from glider.vision.frame_provider import CameraFrameProvider
from glider.vision.video_recorder import ACTIVE_STATES
from glider.vision.zones import ZoneConfiguration

if TYPE_CHECKING:
    from glider.core.glider_core import GliderCore
    from glider.gui.runner.run_page import PiRunPage

logger = logging.getLogger(__name__)

_LIVE_STATES = ("RUNNING", "PAUSED")
# States during which the current run's folder is still the one in use.
_RUN_FOLDER_STATES = ("RUNNING", "PAUSED", "STOPPING")
# On the Pi these hold the graph locked, and make the header pill a way to Run.
_PI_LOCKED_STATES = ("RUNNING", "PAUSED", "INITIALIZING", "STOPPING")

# The node graph's floor in the desktop frame. The Pi lowers the height.
_GRAPH_MIN_SIZE = (400, 300)

# QSettings flag, namespaced alongside the existing first_run/* keys and kept
# separate from ``first_run/tour_complete``: one shared flag would mean sitting
# through the walkthrough silences the setup form nobody has seen yet.
LAB_SETUP_COMPLETE_KEY = "first_run/setup_complete"

#: Set once the GPU offer has been made, whatever the answer (#221). The device
#: check offers the same install for anyone who said no.
GPU_SETUP_OFFERED_KEY = "first_run/gpu_offered"

# --- Stack pages -------------------------------------------------------------
#
# The window's QStackedWidget, by index. The Builder and operator indices are 0
# and 1 and must stay there: they predate the tab bar, and the switching helpers
# (switch_to_builder, _enter_dashboard) and their tests
# were written against those numbers. Landing and Experiment were therefore
# *appended* rather than slotted in at the front, which is why the page order
# does not match the tab order -- see PAGE_BY_TAB below, which is where the two
# are reconciled and the only place that mapping is written down.
PAGE_BUILDER = 0
PAGE_OPERATOR = 1
PAGE_EXPERIMENT = 2
PAGE_LANDING = 3
PAGE_TOOLS = 4

# Which page each tab shows. Keys are from
# :data:`glider.gui.shell.tab_bar.TAB_KEYS`; "dashboard" is the Builder (nodes,
# hardware, camera, properties) and "run" is the operator view, which is the
# vocabulary the tabs use on screen and deliberately not the vocabulary the
# code grew up with.
PAGE_BY_TAB = {
    "dashboard": PAGE_BUILDER,
    "experiment": PAGE_EXPERIMENT,
    "run": PAGE_OPERATOR,
    "tools": PAGE_TOOLS,
}

# The reverse, for moving the tab highlight when a page switch started
# somewhere else -- the View menu, the Pi layout action, a run beginning.
# PAGE_LANDING is deliberately absent: the tab bar is hidden there, so there is
# no tab to highlight.
TAB_BY_PAGE = {page: tab for tab, page in PAGE_BY_TAB.items()}

# The menus that appear on the menu bar, in bar order.
#
# The bar stays, and stays this short, for two reasons written out in spec §9.
# On Windows and Linux an application with no File -> Save reads as unfinished
# rather than clean. And a menu bar is free inventory for a first-time user --
# which counts for more here than in an app with a trained userbase, because
# GLIDER has no existing users and so for the foreseeable future *every* user is
# a first-time one. Same reason the palette greys a disabled command instead of
# hiding it, and a collapsed panel leaves its icon rail behind.
MENU_BAR_TITLES = ("File", "Edit", "Experiment", "View", "Help")

# The menus that came off the bar, and the rule for what may join them:
#
#   a menu leaves the bar only when its actions already have another *visible*
#   home -- a panel button or a toolbar button. The palette does not count.
#
# Hardware and Run satisfy it for the actions anyone reaches for. The Hardware
# panel carries Add Board and Add Device; the toolbar carries Connect, Start and
# Stop; on the Pi, Stop is on the Run page besides.
#
# Experiment and Tools did not satisfy it at all, which is the bug this list now
# exists to prevent. Experiment Settings, Add Subject and Lab Setup have exactly
# one call site each and it is the menu action; so do Behavior Analysis, Batch
# Pose Tracking, Session Review, Device Check and Plugins. Eight actions
# whose only route was a palette you have to know about first -- in an
# application whose own comment three lines up says every user is a first-time
# user. Five strings elsewhere in the app were still telling people to use those
# menus, and the plugin manager had no other door at all.
#
# Three actions in the two menus that stayed off are still palette-only, and are
# named rather than glossed over -- see PALETTE_ONLY_ACTIONS below. Each wants a
# home of its own; none of them is the plugin manager, which is why they are a
# separate piece of work rather than this one.
#
# The distinction that matters is *shown* versus *built*. ``_setup_menu`` builds
# all eight into ``_menus``; the bar shows six of them; ``commands()`` reads all
# eight. One list, two consumers -- rather than a bar and a separate registry
# that would drift, which is the failure this project has hit before.
RELOCATED_MENU_TITLES = ("Hardware", "Run", "Tools")

# The remaining gap, written down so it is a decision rather than an oversight.
#
# These three live in menus that are off the bar and have no panel button, no
# toolbar button and no other caller -- the command palette is the only way to
# reach them with a mouse. Emergency Stop at least appears in the Help dialog's
# shortcut table and answers to Ctrl+Shift+Escape, which is a thin defence for
# the most safety-critical action in the application.
#
# Closing this means giving them real homes: Disconnect All and New Custom
# Device Type belong on the Hardware panel beside Add Board and Add Device, and
# Emergency Stop wants a decision about where a stop control lives rather than a
# button dropped somewhere. Until then the honest thing is a list.
PALETTE_ONLY_ACTIONS = {
    "Hardware": ("New Custom Device Type...", "Disconnect All"),
    "Run": ("Emergency Stop",),
}


def _plain_title(title: str) -> str:
    """``"E&xperiment"`` as the user reads it. A doubled ``&&`` survives."""
    return title.replace("&&", "\x00").replace("&", "").replace("\x00", "&").strip()


# How a board's connection state is painted on the status strip.
#
# **Only CONNECTED is ever green.** RECONNECTING is a board that has already
# dropped once and is trying to come back -- painting that the same green as a
# working board is the single behaviour that would make the strip actively
# harmful, because the whole point of it is that a board failing 40 minutes into
# an unattended run is visible to whoever walks past the rig. CONNECTING gets
# the same amber: an in-flight handshake is not yet a working board either.
# DISCONNECTED is red rather than neutral, matching the status bar's existing
# reading of "no board" as a problem to act on. Anything the strip does not
# recognise -- a driver vocabulary that widened without this file changing --
# falls through to the strip's neutral grey with its raw value in the tooltip.
DEVICE_STATE_BY_BOARD_STATE = {
    BoardConnectionState.CONNECTED: "ok",
    BoardConnectionState.CONNECTING: "warn",
    BoardConnectionState.RECONNECTING: "warn",
    BoardConnectionState.DISCONNECTED: "error",
    BoardConnectionState.ERROR: "error",
}


def _board_state_text(state: object) -> str:
    """A board's *own* word for its state -- ``"reconnecting"``, not ``"warn"``.

    ``DEVICE_STATE_BY_BOARD_STATE`` collapses five board states onto four
    colours, and two of the five share amber. Mapping is what the dot needs and
    is destructive for everything else: "handshake in flight" and "dropped
    mid-recording" are the same colour and are not the same news. This is the
    text that survives the mapping and reaches the tooltip.
    """
    name = getattr(state, "name", None)
    if isinstance(name, str):
        return name.lower()
    return str(state) if state is not None else "unknown"


def _board_detail(board: object, state: object) -> str:
    """What a device dot says on hover, after the board id the strip prefixes.

    The dot is labelled by board id, so the type -- which is what ``board.name``
    actually is -- goes here, where it tells the operator what to go and look
    for rather than which one it is.
    """
    text = _board_state_text(state)
    type_name = getattr(board, "name", None)
    return f"{type_name}, {text}" if type_name else text


def _device_chips(devices: dict) -> list[tuple[str, str, str]]:
    """Strip chips for the devices that hold a link of their own.

    Gated on ``owns_link`` because a pin-based device's state is its board's,
    and a second dot saying the same thing is noise on a rig with twenty LEDs.

    Never raises. A plugin device with an awkward ``link_state`` is skipped
    rather than allowed to blank the strip for everything beside it.

    Labelled by the device's *name*, not its id -- the reverse of the board
    chips built in :meth:`MainWindow._refresh_strip_devices`, and deliberately
    so. A board's name is its *type* ("Arduino Uno"), so the id is strictly
    more useful there. A device's name is operator-chosen and usually
    meaningful ("Left Stim"), so the id would be strictly worse -- except
    when two devices share a name, which is exactly what a bench of six
    identical, still-default-named stimulators looks like. That is the same
    "Arduino Uno" x2 problem ``_refresh_strip_devices`` already solved for
    boards, and it matters more here: peripherals were put on the strip
    specifically so that an indistinguishable one dropping is still visible.
    Disambiguated only on collision, by appending the device id, so a rig
    where every name is already unique keeps the plain, human name.
    """
    entries: list[tuple[str, str, str, str]] = []
    for device_id, device in devices.items():
        try:
            if not getattr(device, "owns_link", False):
                continue
            state = device.link_state
            name = str(getattr(device, "name", None) or device_id)
            device_type = getattr(device, "device_type", "") or "device"
            detail = f"{device_type} · {link_status_text(state)}"
            entries.append((str(device_id), name, link_strip_state(state), detail))
        except Exception:
            logger.warning("Could not read link state from device %s", device_id, exc_info=True)

    name_counts: dict[str, int] = {}
    for _device_id, name, _state, _detail in entries:
        name_counts[name] = name_counts.get(name, 0) + 1

    chips: list[tuple[str, str, str]] = []
    for device_id, name, state, detail in entries:
        label = f"{name} ({device_id})" if name_counts[name] > 1 else name
        chips.append((label, state, detail))
    return chips


def _rig_summary(subset: list[tuple[str, object]], total: int, word: str) -> str:
    """One line for *subset* of a rig of *total* boards.

    A single board is named -- an operator who has to act needs to know which
    one, and one line has room for it. More than one is counted instead, out of
    the total, because "3 of 4 boards down" is the fact that matters and a list
    of ids would not fit the status bar anyway.
    """
    if len(subset) == 1:
        board_id, state = subset[0]
        return f"{board_id} — {_board_state_text(state).title()}"
    if len(subset) == total:
        return f"{total} boards — {word.title()}"
    return f"{len(subset)} of {total} boards {word}"


# How a session state is shown on the run-state pill: ``(pill, detail)``.
#
# The pill has four words and the session has seven states, so three of them
# ride on a detail rather than getting a colour of their own. PAUSED, STOPPING
# and INITIALIZING are all "a run is live and mid-something", which is closer to
# Running than to Idle -- the failure this pill exists to prevent is reading
# "Idle" while hardware is driven. RUNNING becomes "recording" whenever the data
# recorder is actually recording; that is resolved at call time, not here.
RUN_PILL_BY_SESSION_STATE = {
    "IDLE": ("idle", ""),
    "READY": ("idle", "Ready"),
    "INITIALIZING": ("running", "Starting"),
    "RUNNING": ("running", ""),
    "PAUSED": ("running", "Paused"),
    "STOPPING": ("running", "Stopping"),
    "ERROR": ("error", ""),
}


class PropertiesHost(QWidget):
    """A swappable container for the node editor's properties form.

    ``NodeEditorController`` builds a fresh form on every selection and hands it
    over with ``setWidget`` -- the API it used when the properties surface was a
    ``QDockWidget``. Keeping that call shape means the controller did not have
    to change when the dock did, and it is the only thing the controller ever
    asked of the dock.

    Unlike ``QDockWidget.setWidget``, the outgoing form is deleted rather than
    left parented and hidden. A dock quietly accumulated one dead form per node
    the user ever clicked; nothing referenced them again.
    """

    def __init__(self, parent: QWidget | None = None, *, scroll: bool = False) -> None:
        """``scroll``: hold the form in a vertical scroll area (the Pi's half-
        height tab cannot fit a tall form, which would otherwise be crushed)."""
        super().__init__(parent)
        self.setObjectName("propertiesHost")
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(0)
        self._widget: QWidget | None = None
        self._scroll: QScrollArea | None = None
        if scroll:
            self._scroll = QScrollArea(self)
            self._scroll.setWidgetResizable(True)
            self._scroll.setFrameShape(QFrame.Shape.NoFrame)
            self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            self._layout.addWidget(self._scroll)

    def widget(self) -> QWidget | None:
        """The form currently on show, or ``None`` before the first one."""
        return self._widget

    def setWidget(self, widget: QWidget) -> None:  # noqa: N802 - Qt-shaped API
        """Show *widget*, destroying whatever it replaces."""
        previous = self._widget
        if previous is widget:
            return
        if previous is not None:
            if self._scroll is not None:
                self._scroll.takeWidget()
            else:
                self._layout.removeWidget(previous)
            previous.setParent(None)
            previous.deleteLater()
        self._widget = widget
        if self._scroll is not None:
            self._scroll.setWidget(widget)
        else:
            self._layout.addWidget(widget)


def lab_setup_complete(
    settings: QSettings | None = None,
    key: str = LAB_SETUP_COMPLETE_KEY,
) -> bool:
    """Return True once the lab setup form has been shown -- skipped or filled in.

    Mirrors :func:`glider.gui.onboarding.tour.tour_complete`. "Seen" is the
    question, not "answered": Skip is a first-class exit from that form, so a
    skipped setup must never be offered again.
    """
    s = settings if settings is not None else QSettings()
    return bool(s.value(key, False, type=bool))


class MainWindow(QMainWindow):
    """
    Main application window for GLIDER.

    Uses a QStackedWidget to switch between:
    - Index 0: Builder view (Desktop mode with node graph)
    - Index 1: Runner view (Touch-optimized dashboard)
    """

    # Signals
    session_changed = Signal()
    #: The open experiment's type changed (any writer: Experiment tab, a Run-tab
    #: preset, Session Review). Tool windows follow it; see experiment_types.
    experiment_type_changed = Signal(str)
    state_changed = Signal(str)  # Session state name
    error_occurred = Signal(str, str)  # source, message

    # Internal cross-thread marshalling signals
    _core_state_changed = Signal(object)
    _core_error_occurred = Signal(str, object)
    _hardware_connection_changed = Signal(str, object)
    # Marshals a device link change onto the Qt thread. Devices fire from a
    # bleak callback and from a background reconnect task, neither of which is
    # on this thread's call stack.
    _device_link_changed = Signal(str, object)
    # The node the running flow is executing; fires on the flow loop thread
    # when that setting is on.
    # (node_id, active, box): box is "" outside a multi-box run.
    _node_active_changed = Signal(str, bool, str)
    # A box of a multi-box run finished (queued from the flow thread).
    _box_finished = Signal(str)
    _session_dirtied = Signal()
    # Core session replaced; queued so it is safe from the flow loop thread.
    _session_replaced = Signal(object)

    def __init__(
        self,
        core: "GliderCore",
        view_manager: ViewManager | None = None,
        view_mode: ViewMode = ViewMode.AUTO,
        settings: QSettings | None = None,
        recovery_dir: Path | None = None,
        autosave_interval_ms: int | None = None,
    ):
        super().__init__()

        # Set per-window icon as a fallback for window managers (notably some
        # Wayland compositors and older KDE) that read the window icon rather
        # than the QApplication-level icon. Safe even if the app-level icon
        # was already applied in __main__.
        try:
            from glider.assets import get_app_icon

            self.setWindowIcon(get_app_icon())
        except Exception:  # noqa: S110  # pragma: no cover — cosmetic fallback
            pass

        self._core = core
        # Injectable so a test never reads or writes the developer's real
        # first_run/* state -- and, more sharply, so the one-time Lab Setup
        # offer below cannot pop a modal dialog in the middle of a test run.
        self._settings = settings if settings is not None else QSettings()
        if view_manager is not None:
            self._view_manager = view_manager
        else:
            self._view_manager = ViewManager(None)
            self._view_manager.mode = view_mode

        # Undo/Redo stack
        self._undo_stack = UndoStack()

        # Crash recovery (LL-44): the open experiment is copied to a recovery
        # file while it is dirty; see glider.gui.autosave. Built before the UI
        # because _watch_session, reached from _connect_signals, talks to it.
        self._autosave = autosave.Autosaver(
            core,
            recovery_dir=recovery_dir,
            interval_ms=(
                autosave_interval_ms
                if autosave_interval_ms is not None
                else autosave.DEFAULT_INTERVAL_MS
            ),
            is_live=self._run_is_live,
            enabled=lambda: not self._view_manager.is_runner_mode,
            parent=self,
        )

        # Async task tracking
        self._pending_tasks: set = set()

        # UI components
        self._stack: QStackedWidget | None = None
        # The Builder frame, and a page of _stack rather than something around
        # it. That is the whole reason there is no "hide the Builder panels"
        # helper: switching the stack takes the entire frame off screen, so
        # nothing can linger over the operator view (issue #39).
        self._builder_view: AppShell | None = None
        # Top-level navigation and the pages it reaches. All four are built in
        # _setup_ui; declared here so every guard below can read them during
        # construction, before that runs.
        self._tab_bar: ShellTabBar | None = None
        self._landing_page: LandingPage | None = None
        self._experiment_page: ExperimentPage | None = None
        self._tools_page: ToolsPage | None = None
        # The one status strip. Owned by the window rather than by the Builder
        # frame, so the experiment name and run state stay on screen whichever
        # tab is showing -- and so they still report in runner mode, where
        # there is no Builder frame at all.
        self._status_strip: StatusStrip | None = None
        # Runner mode only: the two-row header that holds the strip and the tabs
        # in place of the desktop chrome row, its gear menu, and the bar that
        # carries notifications now that there is no status bar.
        self._pi_header: QWidget | None = None
        self._gear_button: QToolButton | None = None
        self._notice_bar: NoticeBar | None = None
        # The Pi kiosk (LL-67/68): the "last run was cut off" banner under the
        # notice bar, the persistent state behind it, and the USB stick
        # watcher. All stay None until start_kiosk(), which only the runner
        # launch calls, so tests and the desktop never touch ~/.glider/kiosk.
        self._cut_off_bar = None  # CutOffBar
        self._kiosk = None  # glider.kiosk.KioskState
        self._usb_roots: list[Path] = []
        self._usb_watcher = None  # UsbWatcher
        self._usb_picker = None  # UsbPicker, while one is open
        # A stick came in mid-run; offer it once the run is over.
        self._usb_offer_pending = False
        # The live-run marker is on disk (begin_run without end_run yet).
        self._kiosk_run_marked = False
        # Built in runner mode only: stack page 0, the graph over the Builder's
        # panels as tabs. Runner mode has no way into the desktop editor
        # (LL-71), so on the Pi this is page 0 for the life of the window.
        self._pi_dashboard: PiDashboard | None = None
        self._finger_scroll: FingerScroll | None = None  # runner mode
        self._pi_pin_dialog = None  # the open PinPickerDialog, runner mode
        # The editor behind the Metadata and Animals sections, and the two pages
        # it was split into. Both are rebuilt per session; see
        # _experiment_detail_pages.
        self._experiment_details: ExperimentDialog | None = None
        self._experiment_detail_widgets: tuple[QWidget, QWidget] | None = None
        # The node editor's properties form lives inside this; see PropertiesHost.
        self._properties_host: PropertiesHost | None = None
        self._properties_widget: QWidget | None = None
        # View menu panel toggles, kept as attributes so their checked state can
        # follow a panel collapsed by any other route.
        self._left_panel_action: QAction | None = None
        self._right_panel_action: QAction | None = None
        # Ctrl+K. Held so the binding is findable from the window rather than
        # only from Qt's shortcut map; see _install_palette_shortcut.
        self._palette_action: QAction | None = None
        # Every menu the window builds, in menu order -- the four on the bar and
        # the two that are not. _setup_menu fills it; commands() reads it.
        self._menus: list[QMenu] = []
        # The command palette, built on first Ctrl+K rather than at startup:
        # it reads the menus when it opens, so there is nothing for it to do
        # before then.
        self._command_palette: CommandPalette | None = None

        # Toolbar status (initialised here so _on_core_state_change can test)
        self._toolbar_status: QLabel | None = None

        # The session whose dirty state the strip is currently following. Set
        # by _watch_session, which re-registers whenever the object is replaced.
        self._watched_session = None

        # Status bar widgets
        self._conn_dot: QLabel | None = None
        self._conn_label: QLabel | None = None
        self._state_label: QLabel | None = None
        self._stats_label: QLabel | None = None

        # Zone configuration
        self._zone_config = ZoneConfiguration()

        # Reconnection retry tracking
        self._reconnect_retries: dict[str, int] = {}
        self._max_reconnect_retries = 3

        # Panels (created in _setup_ui)
        self._hardware_panel: HardwarePanel | None = None
        self._dash_hardware_panel: HardwarePanel | None = None
        self._device_control_panel: DeviceControlPanel | None = None
        self._node_library_panel: NodeLibraryPanel | None = None
        self._node_editor: NodeEditorController | None = None
        self._camera_panel: CameraPanel | None = None
        # Dashboard camera-stage occupant: a lightweight container that is
        # ALWAYS the dashboard's "camera" panel. The single CameraPanel is
        # reparented into this slot (dashboard shown) or the Builder's Camera
        # tab slot (Builder shown) on view switch — never duplicated (Task 12).
        # Both ends are slots rather than the panel itself: a SidePanel tab
        # whose widget were carried off would leave the panel's stack holding
        # nothing to come back to.
        self._camera_slot: QWidget | None = None
        self._camera_tab_slot: QWidget | None = None
        # Lazily created when the camera panel hands off a finished video
        # tracking run for review (analysis_requested signal).
        self._analysis_dock: QDockWidget | None = None
        # Whether the dock was up when the operator view took the window, so
        # coming back can restore it without reopening one the user closed.
        self._analysis_dock_was_visible = False
        self._analysis_panel = None  # AnalysisPanel, imported + created lazily

        # The Plugins window, and the in-flight open that will produce it.
        # Both are needed to answer "is one already coming?": the catalogue
        # fetch takes seconds, and the menu item is clickable throughout.
        self._plugins_dialog = None  # PluginManagerDialog, created lazily
        self._plugins_task = None  # asyncio.Task for the open in progress

        # Operator (non-Builder) view. Exactly ONE of these is built, chosen by
        # startup mode: the Pi Run page in runner mode (Pi touchscreen), the
        # camera-cockpit DashboardView in desktop mode. The other stays None, so
        # every site that touches a mode-specific widget must guard on it.
        self._dashboard_view = None  # DashboardView (desktop mode)
        self._pi_run_page: PiRunPage | None = None  # runner mode
        self._run_control_panel = None  # RunControlPanel (either view)
        self._run_header = None  # RunHeader (either view)
        # The current run's numbered folder, shown while it records (preset runs).
        self._live_run_folder: Path | None = None
        # A Start is between making its run folder and the core settling.
        self._start_in_flight = False
        # A run went live since the last reset; READY/IDLE then resets run values.
        self._run_was_live = False
        # Rehearse is starting the experiment / started the one now running.
        self._rehearsal_starting = False
        self._rehearsal_started_run = False
        # The no-hardware demo is playing; its run opens in Session Review.
        self._demo_run_pending = False
        self._demo_run_folder: Path | None = None

        # Experiment dialog
        self._experiment_dialog: ExperimentDialog | None = None

        # Update checker — created eagerly so the Help → Check for Updates
        # action and the silent startup check share the same instance and
        # thereby coalesce if both fire at once. Lazy-imported to keep the
        # module import cheap in test contexts that don't need it.
        from glider.updater import UpdateChecker

        self._update_checker = UpdateChecker(self)

        # Setup UI
        self._setup_window()
        self._setup_ui()
        self._setup_menu()
        self._setup_status_bar()
        self._connect_signals()

        # Apply stylesheet
        self._view_manager.apply_stylesheet(self)

        logger.info(f"MainWindow initialized in {self._view_manager.mode.name} mode")

        # Offer the one-time lab setup on a launch where it has never been seen.
        # Deferred so it lands after this window is shown, and after
        # ``first_run.run_first_run_if_needed`` has had its say -- on a fresh
        # install this fires inside the welcome dialog's nested event loop,
        # where the first-run gate turns it away.
        #
        # Without this second call site the offer would reach new installs only:
        # every existing install already has first_run/tour_complete set, so
        # nothing would ever ask them, and they are the people who reported not
        # being able to find these fields in the first place.
        QTimer.singleShot(0, self.offer_lab_setup_once)

        self._autosave.start()
        # After the window is up, like the offer above.
        QTimer.singleShot(0, self.offer_crash_recovery)

    # --- Properties ---

    @property
    def core(self) -> "GliderCore":
        return self._core

    @property
    def view_manager(self) -> ViewManager:
        return self._view_manager

    @property
    def is_runner_mode(self) -> bool:
        return self._view_manager.is_runner_mode

    # --- Window setup ---

    def _setup_window(self) -> None:
        """Configure the main window properties."""
        # ``[*]`` is Qt's placeholder for the modified marker. It has to be in
        # the title for setWindowModified to render anywhere: on macOS it puts
        # the dot in the close button and leaves the text alone, elsewhere it
        # substitutes an asterisk. This is the shell's only unsaved-work
        # indicator now that the strip no longer writes "- edited" beside the
        # name, and it is the one every other application on the platform uses.
        self.setWindowTitle("GLIDER[*] - General Laboratory Interface")
        config = get_config()

        if self._view_manager.is_runner_mode:
            self.setWindowFlags(Qt.WindowType.FramelessWindowHint)
            screen = QApplication.primaryScreen()
            if screen:
                self.setGeometry(screen.geometry())
            self.show()
        else:
            # Both configured sizes are clamped to the screen, and the window is
            # placed as well as sized. The configured 1400x900 on a narrower
            # display is a window the OS centres off the left edge, taking the
            # Builder's first panel tab with it; the configured 1024x768
            # minimum on a smaller display is a window that cannot be dragged
            # back. Nothing else clamps this: AppShell.restore_layout only ever
            # runs once a close has saved a geometry, so a fresh machine has
            # only this.
            fit_window_to_screen(
                self,
                size=(config.ui.default_window_width, config.ui.default_window_height),
                minimum=(config.ui.min_window_width, config.ui.min_window_height),
            )

    def _setup_ui(self) -> None:
        """Set up the main UI components.

        The central widget is a column: the navigation tabs, then the page
        stack. The stack was the central widget until the tabs existed, and
        keeping the tabs *outside* it is what lets them stay put across page
        switches -- a bar built into each page would have to be four bars kept
        in step, and would blink on every switch.
        """
        container = QWidget()
        container.setObjectName("shellContainer")
        column = QVBoxLayout(container)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)

        if self._view_manager.is_runner_mode:
            self._pi_header = self._build_pi_header(container)
            column.addWidget(self._pi_header)
            self._notice_bar = NoticeBar(container)
            column.addWidget(self._notice_bar)
            from glider.gui.runner.cut_off_bar import CutOffBar

            self._cut_off_bar = CutOffBar(container)
            self._cut_off_bar.dismissed.connect(self._on_cut_off_dismissed)
            self._cut_off_bar.yield_to(self._notice_bar)
            column.addWidget(self._cut_off_bar)
        else:
            column.addWidget(self._build_chrome_row(container))

        # Created before the pages: --file opens the experiment while the
        # window is still being built, and that open arms the watcher.
        self._file_watcher = ExperimentFileWatcher(self)
        self._file_watcher.changed_externally.connect(self._on_experiment_changed_externally)
        self._pending_external_change = False
        self._external_change_bar = ExternalChangeBar(container)
        self._external_change_bar.reload_requested.connect(self._on_reload_external_change)
        self._external_change_bar.keep_requested.connect(self._on_keep_own_version)
        column.addWidget(self._external_change_bar)

        self._stack = QStackedWidget(container)
        column.addWidget(self._stack, 1)
        self.setCentralWidget(container)

        self._create_builder_view()
        self._create_runner_view()

        if self._view_manager.is_runner_mode:
            # Built after the runner view, whose hardware, camera and manual
            # control widgets it hosts. The desktop frame is still constructed
            # (the strip and the node editor are wired through it) but never
            # goes on the stack: the kiosk has no way into the desktop editor.
            self._pi_dashboard = self._build_pi_dashboard()
        self._stack.addWidget(self._pi_dashboard or self._builder_view)  # Index 0 -- PAGE_BUILDER
        # Index 1 is the operator view: the Pi Run page (runner) or DashboardView
        # (desktop). _create_runner_view built exactly one of them.
        self._operator_view = self._pi_run_page or self._dashboard_view
        self._stack.addWidget(self._operator_view)  # Index 1 -- PAGE_OPERATOR

        self._create_experiment_page()
        self._stack.addWidget(self._experiment_page)  # Index 2 -- PAGE_EXPERIMENT
        self._create_landing_page()
        self._stack.addWidget(self._landing_page)  # Index 3 -- PAGE_LANDING
        self._create_tools_page()
        self._stack.addWidget(self._tools_page)  # Index 4 -- PAGE_TOOLS

        self._wire_tab_bar()

        if self._view_manager.is_runner_mode:
            # The Pi is a kiosk beside a rig: it is switched on to run a
            # protocol that is already written, so it opens on the operator
            # view and never on a chooser.
            self._stack.setCurrentIndex(PAGE_OPERATOR)
        else:
            self._stack.setCurrentIndex(PAGE_BUILDER)
            self._populate_builder_panels()
        if self._has_open_experiment():
            # --file loaded the experiment into the core before this window
            # existed, so nothing has drawn its graph, zones or panels yet.
            # Open it the way File > Open does.
            self._load_experiment_path(self._core.session.file_path)
        elif not self._view_manager.is_runner_mode:
            self._show_landing()

        self._install_palette_shortcut()

    def _build_chrome_row(self, parent: QWidget) -> QWidget:
        """One strip carrying the experiment name, the tabs and the run state.

        The two used to be separate rows because the strip lived inside
        :class:`~glider.gui.shell.app_shell.AppShell` -- the Dashboard page --
        and the tabs had to sit above the stack to survive a page switch. That
        put two bars of chrome above every screen and, worse, left the
        experiment name and run state invisible on two tabs out of three.

        **The tabs are centred by overlay, not by a stretch.** Both widgets go
        in the same grid cell: the strip fills it, and the tab bar is placed
        over the strip's own central gap with ``AlignHCenter``. A stretch
        between the strip's left and right groups would centre the tabs in
        whatever space those groups left over, so the group would slide
        sideways every time the experiment name changed length -- which reads
        as a rendering bug, because nothing on screen explains the movement.
        Overlaying costs nothing: the strip's middle is empty by construction,
        and the tab bar carries the same CHROME ground, so the seam is
        invisible.

        The strip and tabs are built here only if they do not exist yet: Switch
        to Desktop calls this again to move the Pi header's pair into the row.
        """
        row = QWidget(parent)
        row.setObjectName("shellChromeRow")
        grid = QGridLayout(row)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(0)

        if self._status_strip is None:
            self._status_strip = StatusStrip(row)
        grid.addWidget(self._status_strip, 0, 0)

        if self._tab_bar is None:
            self._tab_bar = ShellTabBar(row)
        grid.addWidget(
            self._tab_bar,
            0,
            0,
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
        )
        return row

    def _build_pi_header(self, parent: QWidget) -> QWidget:
        """The Pi's header: status strip and gear menu over the tabs.

        The desktop chrome row overlays the tabs on the strip, which at 480 px
        covers the experiment name, so here the two are rows. Row one is the
        strip (stretching, its name eliding) beside a gear button that carries
        what the desktop's menus do; row two is the tabs, less Tools. Both
        widgets keep their attribute names, since a lot of code refreshes them.

        The gear's "Connect boards" resolves ``self._hardware_panel`` at click
        time (in ``_on_pi_connect_boards``): the runner-mode panel is built
        after this header is.
        """
        header = QWidget(parent)
        header.setObjectName("piHeader")
        rows = QVBoxLayout(header)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.setSpacing(0)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(0)
        self._status_strip = StatusStrip(header)
        self._status_strip.set_touch_mode(True)
        top.addWidget(self._status_strip, 1)

        # The kiosk's Emergency Stop: in the header so it is on every tab and
        # in every state; the same handler as the desktop's Run menu action.
        from glider.gui.runner.estop import EmergencyStopButton

        self._pi_estop_button = EmergencyStopButton(header)
        self._pi_estop_button.clicked.connect(self._on_emergency_stop)
        top.addWidget(self._pi_estop_button)

        self._gear_button = QToolButton(header)
        self._gear_button.setObjectName("piGearButton")
        self._gear_button.setText("⚙")
        self._gear_button.setAccessibleName("Menu")
        self._gear_button.setFixedSize(44, 44)
        self._gear_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self._gear_button)
        for entry in (
            ("New", self._on_new),
            ("Open…", self._on_open),
            ("Save", self._on_save),
            ("Save As…", self._on_save_as),
            None,
            ("Connect boards…", self._on_pi_connect_boards),
            None,
            ("Help", self._on_help),
            ("Exit", self.close),
        ):
            if entry is None:
                menu.addSeparator()
            else:
                menu.addAction(entry[0]).triggered.connect(entry[1])
        self._gear_button.setMenu(menu)
        top.addWidget(self._gear_button)
        rows.addLayout(top)

        self._tab_bar = ShellTabBar(header)
        self._tab_bar.set_touch_mode(True)
        rows.addWidget(self._tab_bar)
        return header

    def _has_open_experiment(self) -> bool:
        """Whether something was already opened before the window was built.

        True when ``--file`` loaded an experiment during start-up: the landing
        page would then be a chooser standing between the user and the file
        they named on the command line.
        """
        session = self._core.session
        return bool(session is not None and getattr(session, "file_path", None))

    # --- Navigation ---

    def _create_experiment_page(self) -> None:
        """Build the Experiment tab, with its sections built on first visit.

        The builders close over ``self`` rather than being handed finished
        widgets, because the editors bind to session-owned objects that *New*
        and *Open* replace; see :meth:`ExperimentPage.reset`.
        """
        self._experiment_page = ExperimentPage(
            {
                "metadata": lambda: self._experiment_detail_pages()[0],
                "animals": lambda: self._experiment_detail_pages()[1],
                "zones": self._build_zones_section,
                "vocabulary": self._build_vocabulary_section,
                "plugins": self._build_plugins_section,
            },
            parent=self,
            compact=self._view_manager.is_runner_mode,
        )

    def _experiment_detail_pages(self) -> tuple[QWidget, QWidget]:
        """The Metadata and Animals pages, from one shared dialog.

        Both come out of a single :class:`ExperimentDialog`, built on first
        use: the two group boxes are separate pages on the rail but the same
        editor underneath, so a subject added on Animals and the protocol typed on
        Metadata reach the session through one object that knows about both.
        Two dialogs would mean two ``set_session`` targets and two ideas of
        which subject is active.

        A *separate* instance from the one ``Experiment > Settings`` opens:
        :meth:`ExperimentDialog.detach_sections` empties the dialog it is
        called on, so sharing would turn that menu item into an empty window.

        Cached because ``detach_sections`` may only run once per instance.
        Cleared by :meth:`_reset_experiment_page` when the session is replaced.
        """
        if self._experiment_detail_widgets is None:
            dialog = ExperimentDialog(
                session=self._core.session,
                parent=self._experiment_page,
                is_touch_mode=self._view_manager.is_runner_mode,
            )
            dialog.metadata_changed.connect(self._on_experiment_metadata_changed)
            dialog.edit_subject_requested.connect(self._on_edit_subject)
            dialog.recording_directory_changed.connect(self._on_recording_directory_changed)
            # Held for the lifetime of the pages: the group boxes moved out,
            # but every signal and handler still belongs to the dialog, so
            # dropping this reference would collect the editor out from under
            # its own widgets.
            self._experiment_details = dialog
            self._experiment_detail_widgets = dialog.detach_sections(
                compact=self._view_manager.is_runner_mode
            )
        return self._experiment_detail_widgets

    def _reset_experiment_page(self) -> None:
        """Drop the Experiment tab's sections and the editor behind them.

        Called wherever the session or the zone configuration is replaced. The
        dialog goes with the pages: it is bound to the session it was built
        with, and a surviving instance would keep writing subjects into an
        experiment nothing reads any more.
        """
        if self._experiment_page is not None:
            self._experiment_page.reset()
        self._experiment_details = None
        self._experiment_detail_widgets = None
        # The embedded zone editor went with the page (deleteLater); a kept
        # reference made the next camera-arena change call into a deleted
        # widget, raise, and skip saving the arena. Cleared before the refresh
        # below, which may build a new editor and assign it.
        self._zone_editor = None
        # On show (Ctrl+O, a preset switch, an outside reload while on this
        # tab): rebuild now against the new session, or the tab stays blank
        # with its rail item still checked until something is clicked.
        stack = getattr(self, "_stack", None)
        if (
            self._experiment_page is not None
            and stack is not None
            and stack.currentIndex() == PAGE_EXPERIMENT
        ):
            self._experiment_page.refresh()

    def _build_zones_section(self) -> QWidget:
        """The zone editor, embedded and propagating as you draw.

        The editor mutates ``self._zone_config`` in place, so what
        :meth:`_on_zones_changed` does is not "collect the result" but "tell
        everything downstream that the object it already holds has moved on".
        """
        editor = ZoneDialog(
            camera_manager=self._core.camera_manager,
            zone_config=self._zone_config,
            parent=self._experiment_page,
            calibration=self._core.calibration,
            settings=self._settings,
        ).embed(compact=self._view_manager.is_runner_mode)
        editor.zones_changed.connect(self._on_zones_changed)
        # Kept so a later arena calibration reaches its fixed-size inputs.
        self._zone_editor = editor
        return editor

    def _build_plugins_section(self) -> QWidget:
        """The plugin browser, embedded, once its catalogue has been fetched.

        The section is handed a callable rather than the manager itself: plugin
        discovery may not have run when this is built, and the difference
        between "no plugins" and "not asked yet" is the whole reason that
        section says something instead of showing an empty list.
        """
        from glider.gui.panels.plugins_section import PluginsSection

        return PluginsSection(lambda: self._core.plugin_manager, parent=self._experiment_page)

    def _build_vocabulary_section(self) -> QWidget:
        """The lab vocabulary form, embedded."""
        from glider.gui.dialogs.lab_setup_dialog import LabSetupDialog

        return LabSetupDialog(
            parent=self._experiment_page,
            is_touch_mode=self._view_manager.is_runner_mode,
        ).embed(compact=self._view_manager.is_runner_mode)

    def _on_zones_changed(self) -> None:
        """Push the current zone set to everything that reads it.

        The same propagation the modal zone dialog did on ``accept()``, minus
        the reassignment: embedded, the editor was handed this very object and
        has been editing it in place, so there is nothing to fetch back.
        """
        self._apply_zone_config()
        self._save_zones_to_session()

    def _apply_zone_config(self) -> None:
        """Hand ``self._zone_config`` to everything that scores or shows zones.

        New and Open replace the object; skipping any reader here leaves it
        scoring enter/exit against the previous experiment's zones.
        """
        if self._camera_panel:
            self._camera_panel.set_zone_configuration(self._zone_config)
        self._core.cv_processor.set_zone_configuration(self._zone_config)
        self._core.tracking_logger.set_zone_configuration(self._zone_config)
        if hasattr(self._core, "data_recorder"):
            self._core.data_recorder.set_zone_configuration(self._zone_config)
            self._core.data_recorder.set_cv_processor(self._core.cv_processor)
        if self._node_library_panel:
            self._node_library_panel.refresh_zones(self._zone_config)
        if self._node_editor:
            self._node_editor.set_zone_configuration(self._zone_config)

    def _create_tools_page(self) -> None:
        """Build the Tools tab from :meth:`_tool_cards`."""
        self._tools_page = ToolsPage(self._tool_cards(), parent=self, subheading="", plain=True)
        self._tools_page.tool_chosen.connect(self._on_tool_chosen)
        self._tools_page.install_requested.connect(self._on_install_extra)

    def _tool_cards(self) -> list[ToolCard]:
        """The tool cards shared by the Tools tab and the landing page.

        The availability probes are the same ones the Tools menu used, and are
        still lazy imports for the same reason -- they pull the optional
        behavior and vision stacks, which must stay out of startup.

        The difference from the menu is what happens when a probe fails. A menu
        item could only grey itself and hide the reason in a tooltip; a card has
        room to print the install line, which is what turns "Behavior Analysis
        is greyed out" from a support question into something the user can act
        on.
        """
        from glider.gui.behavior.availability import (
            behavior_available,
            missing_behavior_deps,
        )
        from glider.gui.pose_batch.availability import (
            missing_pose_batch_deps,
            pose_batch_available,
        )

        def _install_line(extra: str, missing) -> str:
            return f"Needs the {extra} extra. Missing: {', '.join(missing)}"

        # A frozen build has no pip to install with, so no button to offer.
        installable = not getattr(sys, "frozen", False)

        has_behavior = behavior_available()
        has_pose = pose_batch_available()
        behavior_reason = "" if has_behavior else _install_line("behavior", missing_behavior_deps())

        cards = [
            # First: it is where a pose model starts, before Batch Pose runs one.
            ToolCard(
                key="annotator",
                title="Animal Annotator",
                description=(
                    "Label keypoints on frames from your videos and export a YOLO pose dataset."
                ),
                glyph="annotator",
            ),
            ToolCard(
                key="pose",
                title="Batch Pose Tracking",
                description=(
                    "Run a pose model over directories of videos and write " "DeepLabCut CSVs."
                ),
                glyph="pose",
                available=has_pose,
                unavailable_reason=(
                    "" if has_pose else _install_line("vision", missing_pose_batch_deps())
                ),
                install_extra="vision" if installable else "",
            ),
            ToolCard(
                key="behavior",
                title="Behavior Analysis",
                description=(
                    "Cluster and label behaviour from pose tracks, and train a "
                    "classifier on what you label."
                ),
                glyph="behavior",
                available=has_behavior,
                unavailable_reason=behavior_reason,
                install_extra="behavior" if installable else "",
            ),
            ToolCard(
                key="review",
                title="Session Review",
                description=(
                    "Scrub an analyzed session, select a window, and read what " "is in it."
                ),
                glyph="review",
                available=has_behavior,
                # The same probe: this reads the behavior tool's own outputs.
                unavailable_reason=behavior_reason,
                install_extra="behavior" if installable else "",
            ),
            ToolCard(
                key="multicam",
                title="Multi-Camera Recording",
                description=("Preview, record and monitor every camera in the rig at once."),
                glyph="multicam",
            ),
            ToolCard(
                key="devices",
                title="Device Check",
                description=(
                    "What inference will actually run on, and why. Worth opening "
                    "precisely when something is missing."
                ),
                glyph="devices",
            ),
            ToolCard(
                key="gpu_install",
                title="Install GPU Support",
                description=(
                    "Swap a CPU-only PyTorch for the CUDA build your NVIDIA card can "
                    "run, so tracking and pose models use the GPU."
                ),
                glyph="gpu",
            ),
        ]

        return cards

    def _landing_tool_cards(self) -> list[ToolCard]:
        """The Tools tab's cards plus Plugins, for the landing page.

        Plugins has its own section on the Experiment tab, which is the one
        place it can be found once an experiment is open -- and the one place
        it cannot before. The plugin browser needs no experiment, so the
        landing page offers it alongside the tools.
        """
        return [
            *self._tool_cards(),
            ToolCard(
                key="plugins",
                title="Plugins",
                description="Browse the plugin catalogue and install hardware and analysis add-ons.",
                glyph="plugins",
            ),
        ]

    def _tool_pages(self) -> list[ToolsPage]:
        """Every set of tool cards on screen, so an install reports on all."""
        pages = [getattr(self, "_tools_page", None)]
        landing = getattr(self, "_landing_page", None)
        if landing is not None:
            pages.append(landing.tools())
        return [page for page in pages if page is not None]

    def _on_install_extra(self, extra: str) -> None:
        """Install an extra from its card, then offer the restart that loads it.

        A restart rather than a live re-probe: the availability probes are
        memoized, and the tool windows import their stacks once.
        """
        from glider.plugins.installer import InstallResult, install_extra

        def _status(message: str, busy: bool) -> None:
            for page in self._tool_pages():
                page.set_install_status(extra, message, busy=busy)

        _status(f"Installing the {extra} extra…", True)

        async def _install() -> None:
            try:
                result = await install_extra(
                    extra,
                    on_output=lambda line: _status(line[-120:], True),
                )
            except Exception as exc:  # noqa: BLE001 - report it; never leave the card busy
                # Unreported, the card's Install button stayed disabled on
                # "Installing…" for the rest of the session.
                logger.exception("Installing the %s extra failed", extra)
                result = InstallResult(ok=False, message=f"The install could not run: {exc}")
            # The dialogs run a nested event loop, and the restart closes the
            # window; inside this task both deadlock qasync ("Cannot enter into
            # task"), so they run on the next turn of the Qt loop instead.
            QTimer.singleShot(0, lambda: self._after_install_extra(extra, result))

        self._run_async(_install())

    def _after_install_extra(self, extra: str, result) -> None:
        """Report an extra's install, and offer the restart if it worked."""
        pages = self._tool_pages()
        if not result.ok:
            for page in pages:
                page.set_install_status(extra, f"Install failed: {result.message}", busy=False)
            text = describe_failure(
                f"Could not install {extra}",
                result.message,
                next_step="Check the internet connection, then try again. "
                "Show Details has the installer's output.",
            )
            box = QMessageBox(QMessageBox.Icon.Warning, "Install failed", text, parent=self)
            box.setDetailedText(result.output[-8000:])
            box.exec()
            return
        for page in pages:
            page.set_install_status(extra, "Installed. Restart GLIDER to use it.", busy=True)
        answer = QMessageBox.question(
            self,
            "Restart GLIDER?",
            f"The {extra} extra is installed. GLIDER needs a restart to load it. Restart now?",
        )
        if answer == QMessageBox.StandardButton.Yes:
            self._restart()

    def _restart(self) -> None:
        """Close through the normal path (save prompt included), then relaunch.

        The relaunch waits for interpreter exit, so the old process has let go
        of its serial ports and cameras before the new one reaches for them.
        """
        if self.close():
            import atexit
            import subprocess

            atexit.register(
                subprocess.Popen,
                [sys.executable, "-m", "glider", *sys.argv[1:]],
                start_new_session=True,
            )

    def _on_tool_chosen(self, key: str) -> None:
        """Open the window a card stands for.

        Routed through the same handlers the menu used, rather than duplicating
        their lazy imports and their already-open bookkeeping.
        """
        opener = {
            "behavior": self._open_behavior_analysis,
            "pose": self._open_pose_batch,
            "review": self._open_session_review,
            "annotator": self._open_animal_annotator,
            "multicam": self._open_multi_camera,
            "devices": self._on_gpu_check,
            "gpu_install": self._on_install_gpu_support,
            "plugins": self._on_open_plugins,
        }.get(key)
        if opener is None:  # pragma: no cover - a card with no handler
            logger.warning("No handler for tool card %r", key)
            return
        opener()

    def _create_landing_page(self) -> None:
        """Build the landing page and wire its actions to the window.

        The tool cards ride on the same handlers as the Tools tab's, so a tool
        opened from here is the same window, opened the same way.
        """
        self._landing_page = LandingPage(
            settings=self._settings, parent=self, tool_cards=self._landing_tool_cards()
        )
        self._landing_page.tool_chosen.connect(self._on_tool_chosen)
        self._landing_page.install_requested.connect(self._on_install_extra)
        self._landing_page.new_requested.connect(self._on_landing_new)
        self._landing_page.open_requested.connect(self._on_landing_open)
        self._landing_page.recent_requested.connect(self._on_landing_recent)
        self._landing_page.demo_requested.connect(self._on_landing_demo)

    def _wire_tab_bar(self) -> None:
        """Connect the tabs to the stack, in both directions.

        The return path is the half that is easy to leave out and the half that
        breaks first. Every existing programmatic switch goes through
        ``_stack.setCurrentIndex``; without ``currentChanged`` moving the
        highlight, ``View > Dashboard`` would change the page and leave the tab
        bar claiming you were still on the Builder.
        """
        if self._tab_bar is None or self._stack is None:
            return
        self._tab_bar.tab_selected.connect(self._on_tab_selected)
        self._stack.currentChanged.connect(self._on_page_changed)
        self._on_page_changed(self._stack.currentIndex())

    def _on_tab_selected(self, key: str) -> None:
        """A tab press. Routed through the existing switchers, not the stack.

        ``switch_to_builder`` and ``_enter_dashboard`` do more than move the
        stack -- they carry the single CameraPanel between views and hide or
        restore the Analysis dock. Setting the index directly here would skip
        all of it and leave the camera in the page the user just left.
        """
        if key == "dashboard":
            self.switch_to_builder()
        elif key == "run":
            self._enter_dashboard()
        elif key == "experiment":
            self._show_experiment_tab()
        elif key == "tools":
            self._stack.setCurrentIndex(PAGE_TOOLS)

    def _show_experiment_tab(self) -> None:
        """Show the Experiment page and build whatever section is selected."""
        if self._stack is None or self._experiment_page is None:
            return
        self._stack.setCurrentIndex(PAGE_EXPERIMENT)
        self._experiment_page.refresh()

    def _on_page_changed(self, index: int) -> None:
        """Follow a page switch that did not start at the tab bar.

        Also owns the tab bar's visibility: it is hidden on the landing page,
        where the three tabs would all lead to an experiment that does not
        exist yet.
        """
        if self._tab_bar is None:
            return
        self._tab_bar.setVisible(index != PAGE_LANDING)

        # The strip is on every page now, but its two panel toggles drive the
        # Builder's side panels -- which only exist on the Dashboard. Left up
        # elsewhere they are buttons that collapse something you cannot see.
        if self._status_strip is not None:
            # Runner mode has no Builder panels, and touch mode keeps the
            # toggles hidden on every page.
            if not self._view_manager.is_runner_mode:
                on_dashboard = index == PAGE_BUILDER
                self._status_strip.left_toggle().setVisible(on_dashboard)
                self._status_strip.right_toggle().setVisible(on_dashboard)
            # Nothing is open on the landing page, so there is no name, no run
            # state and no rig to report on.
            self._status_strip.setVisible(index != PAGE_LANDING)

        tab = TAB_BY_PAGE.get(index)
        if tab is not None:
            self._tab_bar.set_current(tab)

    # --- Landing page ---

    def is_on_landing(self) -> bool:
        """Whether the landing page is the page currently showing.

        Public because ``__main__`` needs it: it applies the startup view mode
        by calling :meth:`switch_to_builder`, which would otherwise navigate
        straight off the landing page the window had just chosen.
        """
        return self._stack is not None and self._stack.currentIndex() == PAGE_LANDING

    def _show_landing(self) -> None:
        """Put the landing page up and refresh its recent list."""
        if self._stack is None or self._landing_page is None:
            return
        self._landing_page.refresh_recent()
        self._stack.setCurrentIndex(PAGE_LANDING)

    def _leave_landing(self) -> None:
        """Enter the Experiment tab, from wherever the landing page sent us.

        The Experiment tab and not the Dashboard: whether you arrived by *New*
        or by *Open*, the next thing to do is confirm what this experiment is
        and who is in it. Dropping someone onto a node graph straight from
        *New Experiment* skips the step that makes the recording identifiable
        afterwards -- which is the step that gets forgotten.
        """
        if self._stack is not None and self._stack.currentIndex() == PAGE_LANDING:
            self._show_experiment_tab()

    def _on_landing_new(self) -> None:
        # Stays put when New was refused or its save prompt cancelled, as Open does.
        if self._on_new():
            self._leave_landing()

    def _on_landing_open(self) -> None:
        """*Open Experiment...* from the landing page.

        Stays on the landing page if the file dialog was cancelled or the load
        failed, so a mis-click does not dump the user onto an empty Builder
        they did not ask for.
        """
        self._on_open()
        if self._has_open_experiment():
            self._leave_landing()

    def _on_landing_recent(self, path: str) -> None:
        """Open a recent experiment directly, skipping the file dialog."""
        if not self._check_save():
            return
        if self._load_experiment_path(path):
            self._leave_landing()

    def _on_landing_demo(self) -> None:
        """*Try the Demo*: open the no-hardware demo and run it once.

        Builds on what is already here rather than a demo-only path: the
        experiment is an ordinary ``.glider`` (a mock board, a Zone Input
        node, an LED), loaded the way *Open* loads one, and the bundled clip
        is played by the rehearsal mechanism -- the same one Rehearse uses --
        so what the demo shows is how a real run behaves. When the clip ends
        the run stops and :meth:`_finish_demo` opens it in Session Review.
        """
        from glider import demo
        from glider.first_run import default_data_dir

        video = demo.demo_video_path()
        if not video.is_file():
            QMessageBox.warning(
                self,
                "Demo",
                f"The demo video is missing from this install:\n{video}\n\n"
                "Reinstall GLIDER, or open the demo from a source checkout.",
            )
            return
        if not self._check_save():
            return
        folder = default_data_dir() / "Demo"
        try:
            path = demo.write_demo_experiment(folder, recording_directory=folder / "runs")
        except OSError as e:
            QMessageBox.critical(self, "Demo", f"Could not write the demo to {folder}: {e}")
            return
        if not self._load_experiment_path(str(path)):
            return
        # The Dashboard: the camera view, run controls and the LED in one place.
        self.switch_to_runner()
        if self._camera_panel is None:
            return
        self._demo_run_pending = True
        if not self._camera_panel.rehearse(str(video), show_tracking=True):
            self._demo_run_pending = False
            self._show_status_message("The demo could not start tracking", 6000)

    def _finish_demo(self, folder: Path | None) -> None:
        """Open the demo's run in Session Review, with the clip beside it."""
        from glider import demo

        if folder is None or not folder.is_dir():
            return
        try:
            demo.adopt_demo_video(folder)
        except OSError:
            # Review still opens on the tracking and events; only the picture
            # is missing.
            logger.warning("Could not copy the demo video into %s", folder, exc_info=True)
        from glider.gui.behavior.availability import behavior_available

        if not behavior_available():
            # Session Review needs the behavior extra; say where the run is.
            self._notify_user(
                "Demo finished",
                f"The run is saved in {folder}. Install glider[behavior] to open it "
                "in Session Review.",
                level="info",
            )
            return
        self._open_session_review()
        self._session_review_window.open_path(folder)
        self._show_status_message(f"Demo run saved to {folder}", 8000)

    def _build_help_button(self) -> QToolButton:
        """The round "?" in the menu bar's right corner.

        Holds what used to be the landing page's footer links -- the User Guide
        and lab setup -- so they are one click away on every page instead of
        hanging under the start card.
        """
        button = QToolButton(self)
        button.setObjectName("menuHelpButton")
        button.setText("?")
        button.setToolTip("Help")
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(button)
        menu.addAction("User Guide", self._on_landing_guide)
        menu.addAction("Set up your lab…", self._on_lab_setup)
        menu.addAction("Report a problem…", lambda: self._on_report_problem())
        button.setMenu(menu)
        self._help_button = button
        return button

    def _on_report_problem(self, summary: str | None = None) -> None:
        """Help -> Report a Problem: build the report and show it for review."""
        from glider.gui.dialogs.report_problem_dialog import show_report_problem

        title = f"Unexpected error: {summary}" if summary else ""
        self._report_dialog = show_report_problem(self, summary=summary, title=title[:120])

    def _on_show_logs(self) -> None:
        """Help -> Show Logs: open the log folder in the file manager."""
        from glider.gui.dialogs.report_problem_dialog import open_log_folder

        if not open_log_folder():
            from glider.log_files import log_dir

            self._notify_user("Show logs", f"Could not open {log_dir()}", level="info")

    def show_unexpected_error_notice(
        self, title: str, message: str, summary: str | None = None
    ) -> None:
        """The session's one unexpected-error notice (gui/error_notice.py).

        Non-modal and never stops anything (LL-42). On the desktop it carries
        "Report a problem…" and "Show logs" (LL-43/48); the touch runner has
        no room for dialogs and gets the notice bar, like any other warning.
        """
        if self._view_manager.is_runner_mode:
            self._notify_user(title, message, level="warning")
            return
        logger.warning("%s: %s", title, message)

        def _show() -> None:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Warning)
            box.setWindowTitle(title)
            box.setText(message)
            report = box.addButton("Report a problem…", QMessageBox.ButtonRole.ActionRole)
            logs = box.addButton("Show logs", QMessageBox.ButtonRole.ActionRole)
            box.addButton(QMessageBox.StandardButton.Close)
            # ActionRole buttons close the box too; act on the one pressed.
            report.clicked.connect(lambda: self._on_report_problem(summary))
            logs.clicked.connect(self._on_show_logs)
            box.setWindowModality(Qt.WindowModality.NonModal)
            box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            self._error_notice_box = box
            box.show()

        QTimer.singleShot(0, _show)

    def _on_landing_guide(self) -> None:
        from PySide6.QtGui import QDesktopServices

        from glider.first_run import USER_GUIDE_URL

        QDesktopServices.openUrl(QUrl(USER_GUIDE_URL))

    def _install_palette_shortcut(self) -> None:
        """Bind ``Ctrl+K`` to the command palette, window-wide.

        The action is added to the *window* and never to a menu, so it does not
        list itself: "Command Palette" appearing inside the command palette
        would be the one entry that cannot teach anybody anything.

        ``Ctrl+K`` was checked against every menu action before it was taken,
        and ``test_ctrl_k_is_not_already_taken`` keeps checking, so the day
        somebody wants it for something else the collision is a test failure
        rather than a shortcut that silently stopped working.
        """
        action = QAction("Command Palette", self)
        action.setShortcut(QKeySequence("Ctrl+K"))
        action.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        action.triggered.connect(self._on_palette_requested)
        self.addAction(action)
        self._palette_action = action

    def _create_builder_view(self) -> None:
        """Build the Builder frame: the shell, with the graph as its centre.

        The shell is a page of ``_stack``, not a wrapper around the window.
        Everything the Builder shows lives inside it, so switching the stack to
        the operator view removes the lot in one move — which is why there is no
        helper here that hides Builder panels. Its two side panels start empty;
        ``_populate_builder_panels`` fills them once the panel widgets exist.
        """
        self._graph_view = NodeGraphView()
        self._graph_view.setMinimumSize(*_GRAPH_MIN_SIZE)
        self._graph_view.dry_run_requested.connect(self._on_dry_run_clicked)

        # Create node editor controller
        self._node_editor = NodeEditorController(
            graph_view=self._graph_view,
            session_fn=lambda: self._core.session,
            hardware_manager=self._core.hardware_manager,
            undo_stack=self._undo_stack,
            core=self._core,
        )
        self._node_editor.connect_graph_signals()
        self._node_editor.set_zone_configuration(self._zone_config)

        # Connect controller signals
        self._node_editor.status_message.connect(self._show_status_message)
        self._node_editor.undo_redo_changed.connect(self._update_undo_redo_actions)

        # In runner mode the graph goes to the Pi dashboard, so the frame gets a
        # placeholder centre.
        centre = None if self._view_manager.is_runner_mode else self._graph_view
        self._builder_view = AppShell(centre=centre, strip=self._status_strip)
        self._builder_view.strip.palette_requested.connect(self._on_palette_requested)

    def _on_palette_requested(self) -> None:
        """Open the command palette, from ``Ctrl+K`` or the strip's hint.

        Built on first use and kept, so its position and the overlay it owns
        survive being closed. It is parented to the window rather than to the
        Builder frame: ``Ctrl+K`` should work from whichever page the stack is
        showing, and a palette parented to a hidden page would be hidden too.
        """
        if self._command_palette is None:
            self._command_palette = CommandPalette(self)
            # The source is re-read on every open, so "Undo" is greyed exactly
            # when the Edit menu would grey it. A list captured once here would
            # be a second description of the actions, and would drift.
            self._command_palette.set_command_source(self.commands)
        self._command_palette.open()

    def command_palette(self) -> "CommandPalette | None":
        """The command palette, or ``None`` if nothing has opened one yet."""
        return self._command_palette

    def menus(self) -> list[QMenu]:
        """Every menu the window builds, in menu order.

        Both the four on the menu bar and the four :data:`RELOCATED_MENU_TITLES`
        that are not. The bar is a *view* of the first four of these; this is the
        list itself. Empty in runner mode, which builds no menus at all.
        """
        return list(getattr(self, "_menus", []))

    def commands(self) -> list[Command]:
        """Every action the window offers, read live, in menu order.

        What the palette opens onto, and the definition of "reachable" for this
        window: an action in here can be found and run by someone who has never
        seen GLIDER; an action that is not is an object nothing can invoke.

        Read from the menus on every call rather than cached, because the answer
        includes ``isEnabled()`` and that changes constantly.
        """
        return commands_from_menus(self.menus())

    def _create_runner_view(self) -> None:
        """Build the operator (non-Builder) view for the detected mode.

        Runner mode (Pi touchscreen) gets the Pi Run page, which fits the 480px
        screen. Desktop mode gets the camera-first DashboardView. Exactly one is
        built, so the panels they share (CameraPanel, RunnerDeviceControls,
        HardwarePanel) are never double-owned.
        """
        if self._view_manager.is_runner_mode:
            self._create_pi_run_view()
        else:
            self._create_dashboard_view()
        # The run box's Stop doubles as the emergency stop whenever outputs may
        # be live outside RUNNING / PAUSED (see RunControlPanel), including
        # while a Control-tab function runs with the session still IDLE.
        self._run_control_panel.emergency_stop_requested.connect(self._on_emergency_stop)
        self._runner_device_controls.function_running_changed.connect(
            self._run_control_panel.set_function_busy
        )

    def _create_dashboard_view(self) -> None:
        """Create the desktop Run page: the camera cockpit.

        Header and camera on the left; run box and device controls in the
        right rail. The dashboard keeps its OWN HardwarePanel (``_dash_hardware_panel``),
        built but never shown: it backs the Connect / Ports dialog, and its
        ``refresh_tree`` -> ``hardware_changed`` is the fan-out that refreshes
        the manual controls. The Camera panel is the single
        shared instance the Builder's Camera tab also re-hosts.
        """
        from glider.gui.dashboard.dashboard_view import DashboardView
        from glider.gui.dashboard.panels.run_control_panel import RunControlPanel
        from glider.gui.dashboard.panels.run_header import RunHeader
        from glider.gui.runner.device_controls import RunnerDeviceControls

        # --- Run box (clock, Start / Pause / Stop) ---
        run_control = RunControlPanel(self._core)
        run_control.start_requested.connect(self._on_start_clicked)
        run_control.stop_requested.connect(self._on_stop_clicked)
        run_control.pause_requested.connect(self._on_pause_clicked)
        run_control.resume_requested.connect(self._on_resume_clicked)
        self._run_control_panel = run_control

        # --- Header (title, state pill, field tags) ---
        self._run_header = RunHeader(self._core)
        self._run_header.preset_chosen.connect(self._on_preset_chosen)
        self._run_header.builtin_preset_chosen.connect(self._on_builtin_preset_chosen)
        self._run_header.new_preset_requested.connect(self._on_new_preset)
        self._run_header.save_as_preset_requested.connect(self._on_save_as_preset)
        self._run_header.edit_fields_requested.connect(self._on_edit_preset_fields)
        self._run_header.open_file_requested.connect(self._on_open)
        self._run_header.run_values_changed.connect(self._refresh_run_info)
        self._run_header.show_presets_folder_requested.connect(self._on_show_presets_folder)
        # The pill's READY / NOT READY follows the same board + flow check that
        # enables Start, so the two can never disagree.
        run_control.readiness_changed.connect(self._run_header.set_ready)
        self._run_header.set_ready(run_control.is_ready())

        # --- Manual Controls panel (RunnerDeviceControls) ---
        self._runner_device_controls = RunnerDeviceControls(
            self._core.hardware_manager, session_fn=lambda: self._core.session, compact=True
        )
        self._runner_device_controls.action_write_requested.connect(
            lambda dev_id, action, value: self._run_async(self._drive_action(dev_id, action, value))
        )
        self._runner_device_controls.action_fire_requested.connect(
            lambda dev_id, action: self._run_async(self._drive_action(dev_id, action))
        )
        self._runner_device_controls.action_call_requested.connect(
            lambda dev_id, action, args: self._run_async(self._drive_action(dev_id, action, *args))
        )
        self._runner_device_controls.read_requested.connect(
            lambda dev_id, action: self._run_async(self._drive_read(dev_id, action))
        )
        self._runner_device_controls.function_run_requested.connect(
            lambda start_node_id: self._run_async(self._run_function_async(start_node_id))
        )
        # Only one manual function runs at a time: the run briefly forces the
        # engine's exec-propagation gate to RUNNING and restores it after, so
        # two overlapping runs would corrupt each other's saved state.
        self._manual_run_busy = False

        # --- Camera panel (single reparented singleton). The camera stage
        # hosts a lightweight container slot; the real CameraPanel lives inside
        # whichever view is currently visible (this slot when the dashboard is
        # shown, the Builder's Camera tab when Builder is).
        self._camera_slot = QWidget()
        camera_slot_layout = QVBoxLayout(self._camera_slot)
        camera_slot_layout.setContentsMargins(0, 0, 0, 0)
        self._camera_panel = self._build_camera_panel()

        self._dashboard_view = DashboardView(
            camera=self._camera_slot,
            header=self._run_header,
            run_control=run_control,
            device_controls=self._runner_device_controls,
        )

        # The dashboard's hidden HardwarePanel (see docstring). Parented to the
        # view so it is owned and its dialog centres on the window.
        self._dash_hardware_panel = HardwarePanel(
            hardware_manager=self._core.hardware_manager,
            session_fn=lambda: self._core.session,
            run_async_fn=self._run_async,
            show_add_buttons=False,
            parent=self._dashboard_view,
        )
        self._dash_hardware_panel.hide()
        self._dash_hardware_panel.status_message.connect(self._show_status_message)

        # Initial camera placement: park the single CameraPanel in the dashboard
        # slot. Desktop startup later re-hosts it into the Builder (see
        # _setup_dock_widgets), which is correct because Builder is shown then.
        self._move_camera_to_operator_view()

        # Hardware-change fan-out to the dashboard panels (_setup_dock_widgets
        # builds a separate Builder panel and wires its own fan-out, so there
        # is no double-firing).
        self._dash_hardware_panel.hardware_changed.connect(self._runner_device_controls.refresh)
        self._dash_hardware_panel.refresh_tree()

        # Camera health overlay (fps, dropped frames, REC), once a second.
        self._health_timer = QTimer(self)
        self._health_timer.setInterval(1000)
        self._health_timer.timeout.connect(self._refresh_run_health)
        self._health_timer.start()

    def _create_pi_run_view(self) -> None:
        """Create the Pi Run page, and the panels the Pi dashboard hosts.

        The page is stack page 1. Its header and run box stand in for the
        desktop ones (``_run_header``, ``_run_control_panel``) and its camera
        slot for the desktop camera stage, so the session, run-info and camera
        wiring the desktop uses applies unchanged. Also builds the shared
        HardwarePanel, CameraPanel and RunnerDeviceControls; the Pi dashboard
        hosts them (no duplicates).
        """
        from glider.gui.runner.device_controls import RunnerDeviceControls
        from glider.gui.runner.run_page import PiRunPage

        # --- Run page ---
        page = self._pi_run_page = PiRunPage(self._core)
        page.start_requested.connect(self._on_start_clicked)
        page.stop_requested.connect(self._on_stop_clicked)
        page.pause_requested.connect(self._on_pause_clicked)
        page.resume_requested.connect(self._on_resume_clicked)
        page.header.run_values_changed.connect(self._refresh_run_info)
        page.control.elapsed_updated.connect(self._on_pi_elapsed)
        page.device_tapped.connect(self._on_pi_device_tapped)
        # A run that ended says DONE until the next one, or another experiment.
        self.session_changed.connect(page.header.clear_done)
        self._run_header = page.header
        self._run_control_panel = page.control
        self._camera_slot = page.camera_slot
        self._status_strip.pill_clicked.connect(self._on_pi_pill_clicked)

        # --- Shared Hardware panel (the Pi dashboard's Hardware tab). Its
        # +Board/+Device row follows the graph lock; see _apply_pi_lock.
        self._hardware_panel = HardwarePanel(
            hardware_manager=self._core.hardware_manager,
            session_fn=lambda: self._core.session,
            run_async_fn=self._run_async,
            show_add_buttons=True,
        )
        self._hardware_panel.status_message.connect(self._show_status_message)

        # --- Shared Camera panel (the single reparented CameraPanel), parked
        # video-only in the Run page's slot until the Dashboard tab takes it.
        self._camera_panel = self._build_camera_panel()
        self._move_camera_to_operator_view()

        # --- Manual controls (the Pi dashboard's Control tab) ---
        self._runner_device_controls = RunnerDeviceControls(
            self._core.hardware_manager, session_fn=lambda: self._core.session
        )
        self._runner_device_controls.action_write_requested.connect(
            lambda dev_id, action, value: self._run_async(self._drive_action(dev_id, action, value))
        )
        self._runner_device_controls.action_fire_requested.connect(
            lambda dev_id, action: self._run_async(self._drive_action(dev_id, action))
        )
        self._runner_device_controls.action_call_requested.connect(
            lambda dev_id, action, args: self._run_async(self._drive_action(dev_id, action, *args))
        )
        self._runner_device_controls.read_requested.connect(
            lambda dev_id, action: self._run_async(self._drive_read(dev_id, action))
        )
        self._runner_device_controls.function_run_requested.connect(
            lambda start_node_id: self._run_async(self._run_function_async(start_node_id))
        )
        # Only one manual function runs at a time: the run briefly forces the
        # engine's exec-propagation gate to RUNNING and restores it after, so
        # two overlapping runs would corrupt each other's saved state.
        self._manual_run_busy = False

        # Hardware-change fan-out (owned here since the runner-mode Hardware
        # Panel is constructed here; _build_builder_panels reuses this instance
        # and adds only the strip readouts, so nothing fires twice).
        self._hardware_panel.hardware_changed.connect(page.devices.refresh_devices)
        self._hardware_panel.hardware_changed.connect(self._runner_device_controls.refresh)
        self._hardware_panel.refresh_tree()

    def _on_pi_elapsed(self, text: str) -> None:
        """Put the run clock's mm:ss on the header pill while a run is going.

        The pill keeps the state ``_refresh_strip_run_state`` gave it (REC when
        recording); it is restyled only when the minutes or seconds change.
        """
        state = getattr(self, "_last_session_state", None)
        if not self._view_manager.is_runner_mode or state != "RUNNING":
            return
        strip = self._status_strip
        detail = text.rsplit(".", 1)[0]
        if detail != strip.run_detail():
            strip.set_run_state(strip.run_state(), detail)

    def _on_pi_pill_clicked(self) -> None:
        """A tap on the header pill mid-run goes back to the Run page."""
        state = getattr(self, "_last_session_state", None)
        if self._view_manager.is_runner_mode and state in _PI_LOCKED_STATES:
            self._enter_dashboard()

    # --- Pin editing on the kiosk (LL-70) ---

    def _pi_pins_locked(self) -> bool:
        """Whether a run holds the pins: from Start until it has fully ended."""
        state = getattr(self, "_last_session_state", None)
        return state in _PI_LOCKED_STATES or self._run_is_live()

    def _on_pi_device_tapped(self, device_id: str) -> None:
        """A home-screen tile was tapped: offer its pins, unless a run is live."""
        from glider.gui.runner import pin_edit
        from glider.gui.runner.pin_picker import PinPickerDialog

        device = self._core.hardware_manager.get_device(device_id)
        if device is None:
            return
        name = getattr(device, "name", None) or device_id
        if self._pi_pins_locked():
            self._notify_user(
                "Pins are locked",
                f"Stop the run to change {name}'s pin.",
                level="info",
            )
            return
        if not pin_edit.can_edit_pins(device):
            self._notify_user(
                "No pin to change",
                f"{name} has no pin that can be changed on this screen.",
                level="info",
            )
            return
        session = self._core.session
        config = session.get_device(device_id) if session is not None else None
        roles = dict(config.pins if config is not None else device.pins)
        dialog = PinPickerDialog(
            name,
            roles,
            pin_edit.valid_pins(device),
            pin_edit.pin_owners(self._core.hardware_manager, session, device),
            kind=pin_edit.pin_kind(device),
            parent=self,
        )
        # Over the whole kiosk: a finger needs the room, and nothing else on
        # the screen should be pressed while a pin is half-chosen.
        dialog.setWindowFlags(dialog.windowFlags() | Qt.WindowType.FramelessWindowHint)
        dialog.setGeometry(self.geometry())
        dialog.accepted.connect(lambda: self._apply_pi_pin_change(device_id, dialog.new_pins()))
        dialog.finished.connect(dialog.deleteLater)
        self._pi_pin_dialog = dialog
        dialog.open()

    def _apply_pi_pin_change(self, device_id: str, new_pins: dict[str, int]) -> bool:
        """Move ``device_id`` to ``new_pins`` and save that to the open file.

        Checked again here, not only in the picker: a run may have started, or
        another device taken the pin, while the picker was up. True if the
        change was applied (saved or not).
        """
        from glider.gui.runner import pin_edit

        manager = self._core.hardware_manager
        session = self._core.session
        device = manager.get_device(device_id)
        if device is None or session is None:
            return False
        name = getattr(device, "name", None) or device_id
        if self._pi_pins_locked():
            self._notify_user("Pins are locked", f"Stop the run to change {name}'s pin.")
            return False
        config = session.get_device(device_id)
        old_pins = dict(config.pins if config is not None else device.pins)
        if new_pins == old_pins:
            return False
        problem = pin_edit.pins_problem(manager, session, device, new_pins)
        if problem:
            self._notify_user("Pin not changed", problem)
            return False

        # Provenance first: the first edit hashes the file as it was loaded.
        pin_edit.record_pin_edit(session, device_id, old_pins, new_pins)
        session.update_device(device_id, pins=dict(new_pins))
        # The live device follows: its old pin driven safe, then re-claimed.
        self._run_async(self._hardware_panel.move_device_pins(device_id, dict(new_pins)))
        self._pi_run_page.devices.update_states()

        pins = ", ".join(str(p) for p in new_pins.values())
        if not session.file_path:
            self._notify_user(
                "Pin changed, not saved",
                f"{name} is on pin {pins} until GLIDER closes: this experiment has no file.",
            )
            return True
        try:
            self._core.save_session()
        except Exception as e:
            logger.exception("Could not save a pin change")
            self._notify_user(
                "Pin changed, not saved",
                f"{name} is on pin {pins} until GLIDER closes. Saving failed: {e}",
            )
            return True
        self._watch_open_experiment()
        self._refresh_strip_experiment()
        self._notify_user("Pin saved", f"{name} is now on pin {pins}.", level="info")
        return True

    def _build_camera_panel(self) -> CameraPanel:
        """Construct and fully configure a CameraPanel.

        Extracted so both the runner view and the desktop dock setup can
        share a single CameraPanel instance instead of building duplicates.
        """
        camera_panel = CameraPanel(
            self._core.camera_manager,
            self._core.cv_processor,
            multi_camera_manager=self._core.multi_camera_manager,
        )
        camera_panel.settings_requested.connect(self._on_camera_settings)
        camera_panel.analysis_requested.connect(self._on_open_analysis_panel)
        camera_panel.draw_zones_requested.connect(self._on_video_zones_requested)
        camera_panel.rehearsal_requested.connect(
            lambda path: self._run_async(self._rehearse_async(path))
        )
        camera_panel.rehearsal_ended.connect(lambda: self._run_async(self._end_rehearsal_async()))
        self.state_changed.connect(camera_panel.on_experiment_state)
        self.session_changed.connect(camera_panel.sync_identity_settings)
        camera_panel.set_video_recorder(self._core.video_recorder)
        camera_panel.set_multi_video_recorder(self._core.multi_video_recorder)
        camera_panel.set_tracking_logger(self._core.tracking_logger)
        # Frame-aligned device-state CSV + per-edge event log. CameraPanel
        # ticks both on every processed frame so the device CSV inherits the
        # tracking CSV's `frame` column for one-key joins to the MP4.
        camera_panel.set_data_recorder(self._core.data_recorder)
        camera_panel.set_event_logger(self._core.event_logger)
        # Lets Behavior Input nodes in the flow react to live classification.
        camera_panel.set_live_signals(self._core.live_signals)
        if self._core.calibration is None:
            self._restore_camera_arena()
        camera_panel.set_calibration(self._core.calibration)
        camera_panel._preview.set_calibration(self._core.calibration)
        camera_panel.set_zone_configuration(self._zone_config)
        return camera_panel

    def _move_camera_to_operator_view(self) -> None:
        """Host the single CameraPanel in the active operator view.

        ``_camera_slot`` is the desktop dashboard's camera stage or the Pi Run
        page's camera slot, whichever was built -- used on entry to the
        operator view (including after a desktop->operator switch that had
        moved the camera into the Builder).
        """
        if self._camera_panel is None or self._camera_slot is None:
            return
        self._camera_slot.layout().addWidget(self._camera_panel)
        self._camera_panel.set_controls_visible(False)  # the operator view shows video only

    def _move_camera_to_builder(self) -> None:
        """Host the single CameraPanel in the Builder's Camera tab slot.

        The slot is in the desktop frame's right panel, or in runner mode the Pi
        dashboard's Camera tab.

        Nothing needs hiding at the far end any more. The empty slot the camera
        leaves behind sits inside the Builder frame, and the Builder frame is
        the stack page that has just been switched away from, so it is not on
        screen to look empty.
        """
        if self._camera_tab_slot is not None and self._camera_panel is not None:
            self._camera_tab_slot.layout().addWidget(self._camera_panel)  # reparents
            self._camera_panel.set_controls_visible(True)

    def _populate_builder_panels(self) -> None:
        """Build the Builder's panel widgets and host them in the shell.

        Each widget here is the same object the Builder's dock widgets used to
        wrap — this method re-hosts rather than rewrites. Left panel: Nodes,
        Hardware, Control. Right panel: Properties, Camera.
        """
        self._build_builder_panels()
        self._host_builder_panels_in_shell()

    def _build_builder_panels(self) -> None:
        """Build the panels the desktop frame and the Pi dashboard share.

        The node library, the properties host, the hardware panel (unless the
        runner view built it) and the camera tab slot. Idempotent: the Pi builds
        these at startup, and a second call does nothing.
        """
        if self._node_library_panel is not None:
            return

        def session_fn():
            return self._core.session

        # --- Nodes ---
        self._node_library_panel = NodeLibraryPanel(
            session_fn=session_fn,
            graph_view=self._graph_view,
        )
        self._node_library_panel.status_message.connect(self._show_status_message)
        self._node_library_panel._zone_config = self._zone_config

        # --- Properties ---
        # The node editor replaces this form on every selection, so the tab
        # hosts a container and the form lives inside it. See PropertiesHost.
        self._properties_host = PropertiesHost(scroll=self._view_manager.is_runner_mode)
        self._properties_widget = QWidget()
        properties_layout = QVBoxLayout(self._properties_widget)
        properties_layout.addWidget(QLabel("Select a node to view properties"))
        properties_layout.addStretch()
        self._properties_host.setWidget(self._properties_widget)
        self._node_editor.set_properties_dock(self._properties_host)

        # --- Hardware. The Builder owns its own HardwarePanel, distinct from
        # the dashboard's _dash_hardware_panel. Build it if not already present.
        if getattr(self, "_hardware_panel", None) is None:
            self._hardware_panel = HardwarePanel(
                hardware_manager=self._core.hardware_manager,
                session_fn=session_fn,
                run_async_fn=self._run_async,
            )
            self._hardware_panel.status_message.connect(self._show_status_message)

        # The strip is the roster half of what the two hardware readouts show.
        # ``hardware_connection_change`` reports a board *changing state*, which
        # is not a board being registered or dropped from the manager; without
        # this wire a board added or removed in this panel would not appear on
        # (or leave) the strip until something else happened to that board.
        self._hardware_panel.hardware_changed.connect(self._refresh_hardware_readouts)

        # Wire flow_functions_changed from node editor to node library
        self._node_editor.flow_functions_changed.connect(
            self._node_library_panel.refresh_flow_functions
        )

        # --- Camera. A slot rather than the panel itself: the single
        # CameraPanel commutes between here and the operator view, and a tab
        # whose widget were carried off would have nothing to come back to.
        self._camera_tab_slot = QWidget()
        camera_tab_layout = QVBoxLayout(self._camera_tab_slot)
        camera_tab_layout.setContentsMargins(0, 0, 0, 0)
        if getattr(self, "_camera_panel", None) is None:
            self._camera_panel = self._build_camera_panel()
        # Only take the single CameraPanel when Builder is the active view;
        # otherwise it stays in the operator view. This runs at desktop startup
        # with Builder shown, so the camera correctly lands here then.
        if self._stack is not None and self._stack.currentIndex() == PAGE_BUILDER:
            self._move_camera_to_builder()

    def _host_builder_panels_in_shell(self) -> None:
        """Put the shared panels in the desktop frame, with Control.

        Control is desktop-only and is built here, on the first call; later
        calls do nothing.
        """
        if self._device_control_panel is not None:
            return

        # --- Control ---
        self._device_control_panel = DeviceControlPanel(
            hardware_manager=self._core.hardware_manager,
            run_async_fn=self._run_async,
        )
        self._device_control_panel.status_message.connect(self._show_status_message)
        # The Builder's HardwarePanel is a distinct instance from the
        # dashboard's _dash_hardware_panel; its hardware_changed fans out only
        # to the Builder's own _device_control_panel (and the strip, above).
        self._hardware_panel.hardware_changed.connect(self._device_control_panel.refresh_devices)

        # --- Into the shell. No Files tab: the desktop has File in the menu
        # bar and the palette; only the Pi runner, which has neither, needs one.
        left = self._builder_view.left
        left.add_tab("nodes", "Nodes", self._node_library_panel, "N")
        left.add_tab("hardware", "Hardware", self._hardware_panel, "H")
        left.add_tab("control", "Control", self._device_control_panel, "D")

        right = self._builder_view.right
        right.add_tab("properties", "Properties", self._properties_host, "P")
        right.add_tab("camera", "Camera", self._camera_tab_slot, "C")

        # Refresh hardware tree (which also triggers device combo + runner refresh)
        self._hardware_panel.refresh_tree()

        self._refresh_strip_devices()
        self._refresh_strip_experiment()

        # The layout the user left the Builder in last time. Applied after the
        # tabs exist, because a saved tab key means nothing before then.
        self._builder_view.restore_layout(self._settings)
        self._sync_panel_actions()

    def _build_pi_dashboard(self) -> PiDashboard:
        """The Pi's Dashboard page: the graph over the shared panels as tabs.

        The graph starts in touch mode and locked; the lock also covers the
        properties form and the hardware map (see ``_apply_pi_lock``).
        """
        from PySide6.QtWidgets import QPushButton

        self._build_builder_panels()
        graph = self._graph_view
        graph.set_touch_mode(True)
        graph.set_locked(True)
        # The desktop's 300 px floor plus the panel tabs made the window 642 px
        # tall at the least, past the bottom of an 800x480 screen held landscape.
        graph.setMinimumHeight(120)
        graph.locked_changed.connect(self._apply_pi_lock)
        self._apply_pi_lock(True)

        hardware = QWidget()
        hardware_layout = QVBoxLayout(hardware)
        hardware_layout.setContentsMargins(0, 0, 0, 0)
        connect = QPushButton("Connect boards…")
        connect.setObjectName("piConnectBoardsButton")
        connect.setMinimumHeight(44)
        connect.clicked.connect(self._on_pi_connect_boards)
        hardware_layout.addWidget(connect)
        hardware_layout.addWidget(self._hardware_panel, 1)

        dashboard = PiDashboard(graph)
        dashboard.add_tab("nodes", "Nodes", self._node_library_panel)
        dashboard.add_tab("properties", "Properties", self._properties_host)
        dashboard.add_tab("hardware", "Hardware", hardware)
        dashboard.add_tab("camera", "Camera", self._camera_tab_slot)
        dashboard.add_tab("control", "Control", self._runner_device_controls)

        # Re-sync the manual controls each time their tab is shown: a board may
        # have connected since they were last seen.
        def _on_tab_changed(index: int) -> None:
            if dashboard.tabs().widget(index) is self._runner_device_controls:
                self._runner_device_controls.refresh()

        dashboard.tabs().currentChanged.connect(_on_tab_changed)

        # Finger scrolling: a drag on the content scrolls it, and the thin bars
        # are only indicators. (Control scrolls this way already.)
        self._finger_scroll = FingerScroll()
        self._finger_scroll.add(
            self._node_library_panel,
            self._properties_host,
            self._hardware_panel,
            self._camera_panel,
        )
        return dashboard

    def _fit_pi_graph(self) -> None:
        """On the Pi, put a freshly opened or new flow in view."""
        if self._view_manager.is_runner_mode and self._pi_dashboard is not None:
            self._pi_dashboard.fit_graph()

    def _apply_pi_lock(self, locked: bool) -> None:
        """Extend the graph's lock to the properties form and the hardware map."""
        self._properties_host.setEnabled(not locked)
        self._hardware_panel.set_editable(not locked)

    def _on_pi_connect_boards(self) -> None:
        """⚙ › Connect boards… and the Hardware tab's button: ports, then connect.

        The board dialog only edits the port each board uses, and START waits
        for a connected board, so this is the Pi's one tap path to connecting.
        Not while a run is live: connecting sets the hardware up again, and the
        modal port dialog would cover Stop. Refused before the dialog opens.
        """
        if self._refuse_while_running("connect the boards"):
            return
        self._hardware_panel.show_board_settings_dialog()
        if not self._run_is_live():
            self._on_connect_hardware()

    def _heal_stale_paint(self, *_args) -> None:
        """Schedule a deferred full-window repaint after a central relayout.

        On Windows, relayouts that move QMainWindow separators (switching the
        central stack, showing the Analysis dock, maximize/restore) can leave
        the 1px column at an old separator position unrepainted — it shows as a
        stale #0f1419 hairline over whatever now occupies that area. Deferred
        so it runs after the relayout settles; update() coalesces, so repeated
        triggers cost one repaint.
        """
        QTimer.singleShot(0, self.update)

    # --- The status strip ---

    def _strip(self):
        """The window's status strip, or ``None`` before it is built.

        Reads the window's own attribute rather than the Builder frame's, which
        is what lets the strip keep reporting in runner mode -- where there is
        no Builder frame at all, and where this used to return ``None`` and
        silently drop every refresh.

        ``getattr`` rather than the attribute, because ``_setup_menu`` is
        exercised on its own against an instance whose ``__init__`` was bypassed.
        Every refresh below is reached from a signal that can fire during
        construction, so none of them may assume a strip.
        """
        return getattr(self, "_status_strip", None)

    def _refresh_strip_experiment(self) -> None:
        """Put the session's name on the strip, and its unsaved state on the window.

        Two places, because they are two different jobs. The strip carries the
        name. Unsaved work goes to ``setWindowModified``, which is the
        platform's own indicator -- the dot in the close button on macOS -- and
        replaces the "- edited" the strip used to append to the name.

        Set on the window rather than the strip so it survives a runner-mode
        launch, where there is no strip at all.
        """
        session = self._core.session
        dirty = bool(session is not None and session.is_dirty)
        self.setWindowModified(dirty)

        strip = self._strip()
        if strip is None:
            return
        if session is None:
            strip.set_experiment("", False)
            return
        strip.set_experiment(session.metadata.name or "", dirty)

    def _refresh_strip_devices(self) -> None:
        """Put one dot per registered board on the strip, from real state.

        Read from ``board.state`` rather than from whatever last transition was
        reported, so the strip describes the rig as it is now. See
        :data:`DEVICE_STATE_BY_BOARD_STATE` for why only CONNECTED is green.

        **The label is the board id, not ``board.name``.** ``name`` is the board
        *type* (see :meth:`~glider.hal.base_board.BaseBoard.name`), so a rig with
        two Unos would render "Arduino Uno" twice -- and a label that cannot say
        *which* board to go and look at fails at the one job the dot could not do
        on its own. The id is unique by construction and is the same word every
        log line and disconnection dialog uses. The type is not lost: it goes to
        the tooltip, beside the board's own word for its state.

        Peripherals that hold their own link (``owns_link``) get a chip of their
        own after the boards. A BLE board is the host adapter -- green from the
        moment bleak imports -- so without this the strip has nothing to say about
        the thing that actually came and went.
        """
        strip = self._strip()
        if strip is None:
            return
        devices = []
        for board_id, board in self._core.hardware_manager.boards.items():
            raw = getattr(board, "state", None)
            state = DEVICE_STATE_BY_BOARD_STATE.get(raw)
            # An unmapped state keeps its raw text: the strip renders anything
            # it does not recognise neutral, with the real value in the tooltip.
            devices.append((board_id, state or _board_state_text(raw), _board_detail(board, raw)))
        # Peripherals after boards: the adapter, then what is attached to it.
        devices.extend(_device_chips(self._core.hardware_manager.devices))
        strip.set_devices(devices)

    def _refresh_strip_run_state(self, state_name: str) -> None:
        """Move the run pill to match the session state."""
        strip = self._strip()
        if strip is None:
            return
        pill, detail = RUN_PILL_BY_SESSION_STATE.get(state_name, (None, ""))
        if pill is None:
            # Run state comes from our own code, so an unrecognised one is a
            # bug here rather than a wider vocabulary. Show it as an error
            # carrying the raw name: never as a state that reads as healthy.
            logger.warning("Unrecognised session state %r on the status strip", state_name)
            strip.set_run_state("error", state_name)
            return
        if pill == "running" and not detail and self._core.data_recorder.is_recording:
            pill = "recording"
        strip.set_run_state(pill, detail or None)

    # --- Menu / Toolbar / Status bar ---

    def _menu(self, title: str) -> QMenu:
        """Build one menu, register it, and put it on the bar if it belongs there.

        The single place the bar/registry split is made. A menu whose title is in
        :data:`MENU_BAR_TITLES` is added to the bar; every menu, either way, is
        appended to ``_menus`` in the order it was built -- which is why the
        unfiltered palette still reads File, Edit, Experiment, … and not some
        order that fell out of how the bar was assembled.

        Parented to the window, so a menu that never reaches the bar is still
        owned by something and its actions outlive this call.
        """
        menu = QMenu(title, self)
        self._menus.append(menu)
        if _plain_title(title) in MENU_BAR_TITLES:
            self.menuBar().addMenu(menu)
        return menu

    def _adopt_relocated_shortcuts(self) -> None:
        """Make the shortcuts of off-the-bar menus fire again.

        Qt dispatches a ``QAction``'s shortcut through the widgets the action is
        associated with, and a ``QMenu`` that is never shown is not one of them.
        An action whose only home is a menu off the bar therefore has a shortcut
        that silently stops working -- F5 would no longer start a run, and
        nothing would raise. Adding those actions to the *window* restores the
        dispatch in the same ``WindowShortcut`` context the menu bar gave them,
        which is exactly how ``Ctrl+K`` already works.

        Only actions off the bar are adopted: adopting one that is also in a bar
        menu would give Qt two associations for one shortcut.

        The traversal is :func:`~glider.gui.shell.menu_actions`, the same one
        the palette lists from. It has to be: the palette walks submenus, and
        this used to read one flat level, so an action inside a submenu of an
        off-the-bar menu would have been listed by the palette carrying a
        shortcut that silently did nothing.
        """
        on_the_bar = {
            id(action.menu()) for action in self.menuBar().actions() if action.menu() is not None
        }
        for menu in self._menus:
            if id(menu) in on_the_bar:
                continue
            self.addActions(menu_actions(menu))

    def _setup_menu(self) -> None:
        """Build every menu, and show the four that belong on the bar.

        Experiment, Hardware, Run and Tools are built here exactly as before and
        then not added to the bar. They are not dead: :meth:`commands` reads
        ``_menus`` rather than the bar, so the palette lists them; two of the
        Hardware actions are also buttons on the Hardware panel that owns their
        handler; and :meth:`_adopt_relocated_shortcuts` keeps their keys alive.
        """
        self._menus = []
        if self._view_manager.is_runner_mode:
            return

        menubar = self.menuBar()

        menubar.setCornerWidget(self._build_help_button(), Qt.Corner.TopRightCorner)

        # File menu
        file_menu = self._menu("&File")

        new_action = QAction("&New", self)
        new_action.setShortcut(QKeySequence.StandardKey.New)
        new_action.triggered.connect(self._on_new)
        file_menu.addAction(new_action)

        open_action = QAction("&Open...", self)
        open_action.setShortcut(QKeySequence.StandardKey.Open)
        open_action.triggered.connect(self._on_open)
        file_menu.addAction(open_action)

        file_menu.addSeparator()

        save_action = QAction("&Save", self)
        save_action.setShortcut(QKeySequence.StandardKey.Save)
        save_action.triggered.connect(self._on_save)
        file_menu.addAction(save_action)

        save_as_action = QAction("Save &As...", self)
        save_as_action.setShortcut(QKeySequence("Ctrl+Shift+S"))
        save_as_action.triggered.connect(self._on_save_as)
        file_menu.addAction(save_as_action)

        file_menu.addSeparator()

        exit_action = QAction("E&xit", self)
        exit_action.setShortcut(QKeySequence.StandardKey.Quit)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        # Edit menu
        edit_menu = self._menu("&Edit")

        self._undo_action = QAction("&Undo", self)
        self._undo_action.setShortcut(QKeySequence.StandardKey.Undo)
        self._undo_action.triggered.connect(self._on_undo)
        self._undo_action.setEnabled(False)
        edit_menu.addAction(self._undo_action)

        self._redo_action = QAction("&Redo", self)
        self._redo_action.setShortcut(QKeySequence.StandardKey.Redo)
        self._redo_action.triggered.connect(self._on_redo)
        self._redo_action.setEnabled(False)
        edit_menu.addAction(self._redo_action)

        # Experiment menu
        experiment_menu = self._menu("E&xperiment")

        experiment_settings_action = QAction("Experiment &Settings...", self)
        experiment_settings_action.triggered.connect(self._on_open_experiment_dialog)
        experiment_menu.addAction(experiment_settings_action)

        experiment_menu.addSeparator()

        add_subject_action = QAction("&Add Subject...", self)
        add_subject_action.triggered.connect(lambda: self._on_edit_subject(""))
        experiment_menu.addAction(add_subject_action)

        lab_setup_action = QAction("&Lab Setup...", self)
        lab_setup_action.setToolTip(
            "Define the groups, strains, solutions and routes this lab uses"
        )
        lab_setup_action.triggered.connect(self._on_lab_setup)
        experiment_menu.addAction(lab_setup_action)

        # View menu
        view_menu = self._menu("&View")

        switch_view_action = QAction("Switch to &Runner View", self)
        switch_view_action.setShortcut(QKeySequence("F11"))
        switch_view_action.triggered.connect(self._toggle_view)
        view_menu.addAction(switch_view_action)

        view_menu.addSeparator()

        # Six dock toggles became two panel toggles. Every panel that used to
        # need its own menu item is now a tab, and a collapsed panel is a rail
        # of those tabs rather than nothing — so the menu no longer has to be
        # the way back to a panel somebody closed.
        self._left_panel_action = QAction("&Left Panel", self)
        self._left_panel_action.setCheckable(True)
        self._left_panel_action.setChecked(True)
        self._left_panel_action.triggered.connect(
            lambda checked: self._set_panel_expanded("left", checked)
        )
        view_menu.addAction(self._left_panel_action)

        self._right_panel_action = QAction("&Right Panel", self)
        self._right_panel_action.setCheckable(True)
        self._right_panel_action.setChecked(True)
        self._right_panel_action.triggered.connect(
            lambda checked: self._set_panel_expanded("right", checked)
        )
        view_menu.addAction(self._right_panel_action)

        # The return path. A panel collapsed from the strip, from its rail or by
        # a restored layout has to move the menu item too, or the tick describes
        # a state that is not on screen. (The strip's own buttons are already
        # kept in step by AppShell; this is the same idea one level out.)
        shell = self._shell()
        if shell is not None:
            shell.left.expanded_changed.connect(self._left_panel_action.setChecked)
            shell.right.expanded_changed.connect(self._right_panel_action.setChecked)
        self._sync_panel_actions()

        view_menu.addSeparator()

        pi_view_action = QAction("&Pi Touchscreen (Tabbed)", self)
        pi_view_action.triggered.connect(self._set_pi_touchscreen_layout)
        view_menu.addAction(pi_view_action)

        compact_view_action = QAction("&Compact (1024x768)", self)
        compact_view_action.triggered.connect(lambda: self._set_window_size(1024, 768))
        view_menu.addAction(compact_view_action)

        default_view_action = QAction("&Default Layout", self)
        default_view_action.triggered.connect(self._set_default_layout)
        view_menu.addAction(default_view_action)

        # Hardware menu
        hardware_menu = self._menu("&Hardware")

        add_board_action = QAction("Add &Board...", self)
        add_board_action.triggered.connect(
            lambda: self._hardware_panel and self._hardware_panel._on_add_board()
        )
        hardware_menu.addAction(add_board_action)

        add_device_action = QAction("Add &Device...", self)
        add_device_action.triggered.connect(
            lambda: self._hardware_panel and self._hardware_panel._on_add_device()
        )
        hardware_menu.addAction(add_device_action)

        new_custom_device_action = QAction("New Custom Device &Type...", self)
        new_custom_device_action.triggered.connect(self._on_new_custom_device)
        hardware_menu.addAction(new_custom_device_action)

        hardware_menu.addSeparator()

        connect_action = QAction("&Connect All", self)
        connect_action.triggered.connect(self._on_connect_hardware)
        hardware_menu.addAction(connect_action)

        disconnect_action = QAction("&Disconnect All", self)
        disconnect_action.triggered.connect(self._on_disconnect_hardware)
        hardware_menu.addAction(disconnect_action)

        self._connect_ports_action = QAction("Connect / &Ports…", self)
        self._connect_ports_action.triggered.connect(
            lambda: self._dash_hardware_panel
            and self._dash_hardware_panel.show_board_settings_dialog()
        )
        hardware_menu.addAction(self._connect_ports_action)

        # Run menu
        run_menu = self._menu("&Run")

        start_action = QAction("&Start", self)
        start_action.setShortcut(QKeySequence("F5"))
        start_action.triggered.connect(self._on_start_clicked)
        run_menu.addAction(start_action)

        stop_action = QAction("S&top", self)
        stop_action.setShortcut(QKeySequence("Shift+F5"))
        stop_action.triggered.connect(self._on_stop_clicked)
        run_menu.addAction(stop_action)

        # Walks the flow on the Dashboard's canvas without running it (LL-59).
        self._dry_run_action = QAction("&Dry Run", self)
        self._dry_run_action.setShortcut(QKeySequence("Ctrl+F5"))
        self._dry_run_action.triggered.connect(self._on_dry_run_clicked)
        run_menu.addAction(self._dry_run_action)

        run_menu.addSeparator()

        emergency_action = QAction("&Emergency Stop", self)
        emergency_action.setShortcut(QKeySequence("Ctrl+Shift+Escape"))
        emergency_action.triggered.connect(self._on_emergency_stop)
        run_menu.addAction(emergency_action)

        # Tools menu
        tools_menu = self._menu("&Tools")

        # First: making a pose model comes before running one. Labelling needs
        # only OpenCV, so it is never greyed out; training (#224 phase 2) will
        # carry the vision-extra probe.
        animal_annotator_action = QAction("&Animal Annotator…", self)
        animal_annotator_action.setStatusTip(
            "Label keypoints on frames from your videos and export a YOLO pose dataset"
        )
        animal_annotator_action.triggered.connect(self._open_animal_annotator)
        tools_menu.addAction(animal_annotator_action)

        behavior_action = QAction("&Behavior Analysis…", self)
        behavior_action.triggered.connect(self._open_behavior_analysis)
        # Lazy import: keep GLIDER startup free of the behavior/Qt-heavy
        # window and the optional [behavior] dependency probe until the menu
        # is actually built.
        from glider.gui.behavior.availability import (
            behavior_available,
            missing_behavior_deps,
        )

        if not behavior_available():
            behavior_action.setEnabled(False)
            behavior_action.setToolTip(
                "Install the behavior extra: pip install glider[behavior] "
                f"(missing: {', '.join(missing_behavior_deps())})"
            )

        pose_batch_action = QAction("Batch &Pose Tracking…", self)
        pose_batch_action.setStatusTip(
            "Run a pose model over directories of videos and write DeepLabCut CSVs"
        )
        pose_batch_action.triggered.connect(self._open_pose_batch)
        # Lazy import for the same reason as the behavior probe above.
        from glider.gui.pose_batch.availability import (
            missing_pose_batch_deps,
            pose_batch_available,
        )

        if not pose_batch_available():
            pose_batch_action.setEnabled(False)
            pose_batch_action.setToolTip(
                "Install the vision extra: pip install glider[vision] "
                f"(missing: {', '.join(missing_pose_batch_deps())})"
            )
        # Pose first: Behavior Analysis consumes the keypoints it writes.
        tools_menu.addAction(pose_batch_action)
        tools_menu.addAction(behavior_action)

        multi_camera_action = QAction("&Multi-Camera Recording…", self)
        multi_camera_action.setStatusTip(
            "Preview, record and monitor every camera in the rig at once"
        )
        multi_camera_action.triggered.connect(self._open_multi_camera)
        tools_menu.addAction(multi_camera_action)

        review_action = QAction("&Session Review…", self)
        review_action.setStatusTip(
            "Scrub an analyzed session, select a window, and read what is in it"
        )
        review_action.triggered.connect(self._open_session_review)
        # Shares the behavior extra's probe: it reads the same outputs.
        if not behavior_available():
            review_action.setEnabled(False)
            review_action.setToolTip(
                "Install the behavior extra: pip install glider[behavior] "
                f"(missing: {', '.join(missing_behavior_deps())})"
            )
        tools_menu.addAction(review_action)

        # GPU / device diagnostics. Always enabled — it's most useful precisely
        # when torch or a GPU is missing, and it reports that cleanly.
        gpu_check_action = QAction("&Device Check…", self)
        gpu_check_action.triggered.connect(self._on_gpu_check)
        tools_menu.addAction(gpu_check_action)

        gpu_install_action = QAction("Install GPU &Support…", self)
        gpu_install_action.setStatusTip("Install the CUDA build of PyTorch for an NVIDIA GPU")
        gpu_install_action.triggered.connect(self._on_install_gpu_support)
        tools_menu.addAction(gpu_install_action)

        plugins_action = QAction("&Plugins…", self)
        plugins_action.setStatusTip("Browse the plugin catalogue and install from it")
        plugins_action.triggered.connect(self._on_open_plugins)
        tools_menu.addAction(plugins_action)

        # Help menu
        help_menu = self._menu("&Help")

        help_action = QAction("&GLIDER Help", self)
        help_action.setShortcut(QKeySequence("F1"))
        help_action.triggered.connect(self._on_help)
        help_menu.addAction(help_action)

        replay_tour_action = QAction("&Replay Tutorial", self)
        replay_tour_action.triggered.connect(self._start_tour)
        help_menu.addAction(replay_tour_action)

        # "Check for Updates…" uses the same checker instance as the silent
        # startup check, so an in-flight check is coalesced rather than run
        # twice. The ellipsis follows platform convention for an action that
        # opens a dialog.
        check_updates_action = QAction("Check for &Updates…", self)
        check_updates_action.triggered.connect(lambda: self.check_for_updates(silent=False))
        help_menu.addAction(check_updates_action)

        help_menu.addSeparator()

        # Review-then-open: nothing leaves the machine until the user confirms
        # in the dialog, and GitHub shows it once more before filing (LL-48).
        report_action = QAction("&Report a Problem…", self)
        report_action.setStatusTip("Open a pre-filled GitHub issue, after you review it")
        report_action.triggered.connect(lambda: self._on_report_problem())
        help_menu.addAction(report_action)

        show_logs_action = QAction("Show &Logs", self)
        show_logs_action.setStatusTip("Open the folder holding GLIDER's log files")
        show_logs_action.triggered.connect(self._on_show_logs)
        help_menu.addAction(show_logs_action)

        help_menu.addSeparator()

        about_action = QAction("&About GLIDER", self)
        about_action.triggered.connect(self._on_about)
        help_menu.addAction(about_action)

        # Last, because it reads the menus once they are populated.
        self._adopt_relocated_shortcuts()

    def _open_behavior_analysis(self) -> None:
        """Open (or re-surface) the Behavior Analysis window.

        Constructed lazily on first use and kept on ``self`` so it isn't
        garbage-collected; the import is deferred so GLIDER startup never
        pulls in the behavior/Qt-heavy window unless the user asks for it.
        """
        from glider.gui.behavior.window import BehaviorAnalysisWindow

        if getattr(self, "_behavior_window", None) is None:
            self._behavior_window = BehaviorAnalysisWindow(parent=None)
            self._behavior_window.open_in_session_review.connect(self._open_session_review_on)
        self._behavior_window.show()
        self._behavior_window.raise_()
        self._behavior_window.activateWindow()

    def _open_animal_annotator(self) -> None:
        """Open (or re-surface) the Animal Annotator window (#224)."""
        from glider.gui.animal_annotator.window import AnimalAnnotatorWindow

        if getattr(self, "_animal_annotator_window", None) is None:
            self._animal_annotator_window = AnimalAnnotatorWindow(
                parent=None, settings=self._settings
            )
        self._animal_annotator_window.show()
        self._animal_annotator_window.raise_()
        self._animal_annotator_window.activateWindow()

    def _open_pose_batch(self) -> None:
        """Open (or re-surface) the Batch Pose Tracking window.

        Same lazy-import + keep-on-self pattern as the behavior window: the
        import pulls in the pose stack (and transitively torch), so it stays
        out of GLIDER startup.
        """
        from glider.gui.pose_batch.window import PoseBatchWindow

        if getattr(self, "_pose_batch_window", None) is None:
            self._pose_batch_window = PoseBatchWindow(parent=None)
            self.experiment_type_changed.connect(self._pose_batch_window.set_experiment_type)
        self._pose_batch_window.set_experiment_type(self._experiment_type())
        self._pose_batch_window.show()
        self._pose_batch_window.raise_()
        self._pose_batch_window.activateWindow()

    def _open_multi_camera(self) -> None:
        """Open (or re-surface) the Multi-Camera Recording window.

        Same keep-on-self pattern as the other tool windows, so closing it and
        reopening does not rebuild the grid or lose the status history. It is
        given the core's manager and recorder rather than its own, so it shows
        the same session the camera panel does rather than a second one.
        """
        from glider.gui.multi_camera.window import MultiCameraWindow

        if getattr(self, "_multi_camera_window", None) is None:
            self._multi_camera_window = MultiCameraWindow(
                self._core.multi_camera_manager,
                recorder=self._core.multi_video_recorder,
                base_settings=self._core.camera_manager.settings,
                session=lambda: self._core.session,
                parent=None,
            )
        # Nothing to re-attach here: the window reconnects and re-enumerates in
        # its own showEvent, which is also the path a reopen after a close has
        # to go through to get its cameras streaming again.
        self._multi_camera_window.show()
        self._multi_camera_window.raise_()
        self._multi_camera_window.activateWindow()

    def _open_session_review(self) -> None:
        """Open (or re-surface) the session review window.

        Same lazy-import + keep-on-self pattern as the other tool windows, so
        the pandas/pose imports stay out of GLIDER startup.
        """
        from glider.gui.behavior.analysis_window import AnalysisWindow

        if getattr(self, "_session_review_window", None) is None:
            self._session_review_window = AnalysisWindow(parent=None)
            self.experiment_type_changed.connect(self._session_review_window.set_experiment_type)
            self._session_review_window.experiment_type_chosen.connect(self._set_experiment_type)
        self._session_review_window.set_experiment_type(self._experiment_type())
        self._session_review_window.show()
        self._session_review_window.raise_()
        self._session_review_window.activateWindow()

    def _open_session_review_on(self, folder: str) -> None:
        """Open Session Review on a folder of sessions (Behavior Apply's output).

        Separate from :meth:`_open_session_review`, which menu ``triggered(bool)``
        signals call: a folder parameter there would receive their ``False``.
        """
        self._open_session_review()
        self._session_review_window.load_folder(Path(folder))

    def _shell(self) -> AppShell | None:
        """The Builder frame, or ``None`` if there is not one yet.

        ``getattr`` rather than the attribute, because ``_setup_menu`` is
        exercised on its own against an instance whose ``__init__`` was bypassed
        -- the pattern the dock toggles used before it, for the same reason.
        """
        return getattr(self, "_builder_view", None)

    def _set_panel_expanded(self, side: str, expanded: bool) -> None:
        """Expand or collapse one side panel from the View menu."""
        shell = self._shell()
        if shell is None:
            return
        panel = shell.left if side == "left" else shell.right
        panel.set_expanded(expanded)

    def _sync_panel_actions(self) -> None:
        """Make the View menu ticks match the panels as they actually are."""
        shell = self._shell()
        if shell is None:
            return
        for action, panel in (
            (getattr(self, "_left_panel_action", None), shell.left),
            (getattr(self, "_right_panel_action", None), shell.right),
        ):
            if action is not None:
                action.setChecked(panel.expanded)

    def _setup_toolbar(self) -> None:
        """Set up the toolbar."""
        if self._view_manager.is_runner_mode:
            return

        toolbar = QToolBar("Main Toolbar")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)
        # Kept as attributes so the onboarding tour can spotlight the Start
        # button (via toolbar.widgetForAction) — see tour_targets().
        self._toolbar = toolbar

        new_action = toolbar.addAction("New")
        new_action.triggered.connect(self._on_new)

        open_action = toolbar.addAction("Open")
        open_action.triggered.connect(self._on_open)

        save_action = toolbar.addAction("Save")
        save_action.triggered.connect(self._on_save)

        toolbar.addSeparator()

        connect_action = toolbar.addAction("Connect")
        connect_action.triggered.connect(self._on_connect_hardware)

        toolbar.addSeparator()

        start_action = toolbar.addAction("Start")
        start_action.triggered.connect(self._on_start_clicked)
        self._start_action = start_action

        stop_action = toolbar.addAction("Stop")
        stop_action.triggered.connect(self._on_stop_clicked)

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        toolbar.addWidget(spacer)

        self._toolbar_status = QLabel("IDLE")
        self._toolbar_status.setProperty("statusIndicator", True)
        self._toolbar_status.setProperty("statusState", "IDLE")
        toolbar.addWidget(self._toolbar_status)

    def _setup_status_bar(self) -> None:
        """Set up the status bar with connection, state, and stats."""
        if self._view_manager.is_runner_mode:
            return

        status_bar = QStatusBar()
        status_bar.setSizeGripEnabled(False)
        self.setStatusBar(status_bar)

        # Connection indicator (left)
        conn_widget = QWidget()
        conn_layout = QHBoxLayout(conn_widget)
        conn_layout.setContentsMargins(4, 0, 4, 0)
        conn_layout.setSpacing(4)

        self._conn_dot = QLabel("\u2022")
        self._conn_dot.setStyleSheet(f"color: {colors.ERROR}; font-size: 16px;")
        conn_layout.addWidget(self._conn_dot)

        self._conn_label = QLabel("No board")
        self._conn_label.setProperty("textRole", "muted")
        conn_layout.addWidget(self._conn_label)

        status_bar.addWidget(conn_widget)

        # Separator
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.VLine)
        sep.setStyleSheet(f"color: {colors.BORDER};")
        sep.setFixedHeight(14)
        status_bar.addWidget(sep)

        # State label
        self._state_label = QLabel("State: IDLE")
        self._state_label.setProperty("textRole", "muted")
        status_bar.addWidget(self._state_label)

        # Stats (right-aligned)
        self._stats_label = QLabel("")
        self._stats_label.setProperty("textRole", "disabled")
        status_bar.addPermanentWidget(self._stats_label)

    def _show_status_message(self, message: str, timeout: int = 0) -> None:
        """Show a status bar message if not in runner mode."""
        if self._view_manager.is_runner_mode:
            logger.debug(f"Status (runner mode): {message}")
            return
        self.statusBar().showMessage(message, timeout)

    def _notify_user(
        self,
        title: str,
        message: str,
        level: str = "warning",
        timeout_ms: int = 8000,
    ) -> None:
        """
        Surface a user-visible notification without blocking the event loop.

        In desktop mode this schedules a non-modal ``QMessageBox`` on the next
        Qt event-loop tick (so it can't freeze an in-flight async coroutine).
        In runner mode (touch kiosk, usually on the Pi) we avoid modal popups
        entirely — runner mode is responsiveness-sensitive and dialogs don't
        work well with touch input — and instead post to the notice bar under
        the header + log at the appropriate level.

        Args:
            title: Short title for the notification.
            message: Body text.
            level: "info", "warning", or "critical" — affects log level and,
                in desktop mode, the QMessageBox icon.
            timeout_ms: Unused now. It timed the runner-mode status message; the
                notice bar stays up until it is tapped (or a critical replaces it).
        """
        log_message = f"{title}: {message}"
        if level == "critical":
            logger.error(log_message)
        elif level == "warning":
            logger.warning(log_message)
        else:
            logger.info(log_message)

        if self._view_manager.is_runner_mode:
            # No modal dialogs on the touch dashboard, and no status bar: the
            # notice bar under the header carries it.
            if getattr(self, "_cut_off_bar", None) is not None:
                # Before the notice shows, not on its Show event: showing it
                # lays the window out at once, and with both rows up the
                # landscape kiosk grows past 480 px and never shrinks back.
                # The banner comes back when the notice is dismissed.
                self._cut_off_bar.hide()
            self._notice_bar.show_notice(title, message, level)
            return

        # Desktop mode: schedule the dialog on the next event-loop tick so the
        # calling async coroutine gets to finish returning control to the loop
        # before the modal box grabs focus.
        def _show() -> None:
            icon = QMessageBox.Icon.Warning
            if level == "critical":
                icon = QMessageBox.Icon.Critical
            elif level == "info":
                icon = QMessageBox.Icon.Information
            box = QMessageBox(self)
            box.setIcon(icon)
            box.setWindowTitle(title)
            box.setText(message)
            box.setStandardButtons(QMessageBox.StandardButton.Ok)
            # Non-modal: don't block the event loop.
            box.setWindowModality(Qt.WindowModality.NonModal)
            box.show()

        QTimer.singleShot(0, _show)

    # --- Signal wiring ---

    def _connect_signals(self) -> None:
        """Connect internal signals."""
        self._core_state_changed.connect(self._on_core_state_change)
        self._core_error_occurred.connect(self._on_core_error)
        self._hardware_connection_changed.connect(self._on_hardware_connection_change)
        self._device_link_changed.connect(self._on_device_link_change)

        self._core.on_state_change(lambda state: self._core_state_changed.emit(state))
        self._core.on_error(lambda source, error: self._core_error_occurred.emit(source, error))
        # Through a signal like the callbacks above: with the flow on its own
        # loop thread this fires there, and the graph must be touched here.
        # From the GUI thread (the default) the signal delivers directly.
        self._node_active_changed.connect(self._on_node_active_changed)
        # The box is read here, on the flow's side: the callback runs inside
        # the task that entered the node, which carries its box.
        from glider.core.flow_engine import current_box

        self._core.flow_engine.on_node_active(
            lambda node_id, active: self._node_active_changed.emit(
                node_id, active, current_box() or ""
            )
        )
        self._core.flow_engine.on_box_complete(lambda box: self._box_finished.emit(box))
        self._box_finished.connect(self._on_box_finished)
        self._core.hardware_manager.on_connection_change(
            lambda board_id, state: self._hardware_connection_changed.emit(board_id, state)
        )
        self._core.hardware_manager.on_device_connection_change(
            lambda device_id, state: self._device_link_changed.emit(device_id, state)
        )

        # The unsaved-work marker. ``ExperimentSession._mark_dirty`` is the one
        # place that knows work has become unsaved -- every node, connection,
        # position and metadata change goes through it -- and until now it
        # reached nothing in the GUI, so the strip read "Untitled Experiment"
        # with no marker after a graph had been built. The window title is set
        # once and never updated, which made the strip the only indicator there
        # was, and it was silent for the commonest way of creating unsaved work.
        #
        # Wired to the session rather than to ``undo_redo_changed``, which fires
        # only for the four undoable graph edits: dragging a node marks the
        # session dirty and pushes nothing, so a marker hung off the undo stack
        # would stay silent through it. Marshalled through a signal for the same
        # reason as the two above -- ``_mark_dirty`` is called from callbacks
        # this window does not own.
        self._session_dirtied.connect(self._refresh_strip_experiment)
        # Through a signal: with the flow loop thread on (core/flow_loop.py) the
        # core can replace the session from that thread, and _watch_session
        # touches widgets.
        self._session_replaced.connect(self._watch_session)
        self._core.on_session_change(self._session_replaced.emit)
        self._watch_session(self._core.session)

        # _runner_device_controls is built in both operator views (shared).
        self.session_changed.connect(self._runner_device_controls.refresh)
        self.session_changed.connect(self._surface_load_warnings)
        self.session_changed.connect(self._refresh_strip_experiment)
        # The experiment type is one shared value (core/experiment_types.py):
        # whichever writer changes it, the tool windows hear about it here.
        self._last_experiment_type: str | None = None
        self._session_dirtied.connect(self._broadcast_experiment_type)
        self.session_changed.connect(self._broadcast_experiment_type)
        # Node subtitles name the device each node drives; a device renamed or
        # removed on the Hardware panel dirties the session, so follow that.
        self._session_dirtied.connect(self._refresh_node_subtitles)
        # A new or newly-opened session is a *new rig*: both paths call
        # ``hardware_manager.clear()``, and File -> Open then registers the
        # boards the file names. Nothing about that is a board changing state,
        # so without this the readouts would keep describing the previous
        # experiment's boards -- green -- over an empty manager.
        self.session_changed.connect(self._refresh_hardware_readouts)
        # The operator view's header and run box (the desktop dashboard's, or
        # the Pi Run page's).
        if self._run_control_panel is not None:
            self.session_changed.connect(self._run_header.refresh)
            self.session_changed.connect(self._refresh_run_info)
            self.session_changed.connect(self._run_control_panel.refresh)

        # Backstop for a bleak disconnect callback that never fires (spec §5).
        # __init__ runs before qasync starts the loop, so this no-ops here;
        # the hardware-connect path below starts it for real once there is one.
        self._core.hardware_manager.start_link_supervisor()

    def _watch_session(self, session) -> None:
        """Follow *session*'s dirty state, whichever session that now is.

        ``new_session`` and ``load_session`` build a **new** ``ExperimentSession``
        object, so a hook registered once at startup would go quiet the moment
        the user pressed File -> New. Re-registering per session is what keeps
        the marker honest for the rest of the run; the identity check is because
        not every session-change notification replaces the object.
        """
        if session is None or session is self._watched_session:
            return
        replaced = self._watched_session is not None
        self._watched_session = session
        if replaced and getattr(self, "_autosave", None) is not None:
            # The old experiment was saved or its changes dropped (New, Open,
            # Don't Save); either way its recovery copy is no longer wanted.
            self._autosave.discard()
        session.on_change(self._session_dirtied.emit)
        self._refresh_strip_experiment()
        # The new session starts IDLE without a state transition, so the
        # toolbar, strip and state label would keep reading the old one's
        # READY or ERROR until the next change. Say its state now.
        last = getattr(self, "_last_session_state", None)
        if replaced and last is not None and last != session.state.name:
            self._on_core_state_change(session.state)

    @Slot(object)
    def _on_core_state_change(self, state) -> None:
        """Handle core state changes.

        On entry into ERROR, surface an unmissable critical notification.
        ERROR after a STOP can mean ``_set_all_devices_low`` failed and at
        least one hardware output may still be active — the operator
        cannot distinguish that from a transient error from the status-bar
        color alone, so we explicitly call ``_notify_user`` at ``critical``
        level (which opens a non-modal critical dialog in desktop mode,
        or a long-timeout status message in runner mode).
        Dedup via ``_last_session_state`` so repeated state callbacks for
        the same state don't spam the user.
        """
        state_name = state.name
        prev_state = getattr(self, "_last_session_state", None)
        self._last_session_state = state_name
        self.state_changed.emit(state_name)

        # Update the operator view (whichever was built for this mode).
        if self._dashboard_view is not None:
            self._dashboard_view.update_state(
                state_name, recording=bool(self._core.data_recorder.is_recording)
            )
        if self._pi_run_page is not None:
            self._pi_run_page.update_state(state_name)
            self._pi_run_page.set_camera_visible(self._core.camera_manager.is_streaming)
        if self._view_manager.is_runner_mode:
            # The manual controls sit on the Pi dashboard's Control tab.
            self._runner_device_controls.update_state(state_name)
            # A run holds the graph locked; it stays locked after, but the
            # toggle is free again.
            graph = self._graph_view
            if state_name in _PI_LOCKED_STATES:
                graph.set_locked(True)
                graph.set_lock_enabled(False)
            else:
                graph.set_lock_enabled(True)

        self._refresh_strip_run_state(state_name)
        # Connect / Disconnect on a board mid-run re-initialise or drop the
        # outputs under the flow; the hardware tree withholds them meanwhile.
        for panel in (self._hardware_panel, self._dash_hardware_panel):
            if panel is not None:
                panel.set_run_live(state_name in _PI_LOCKED_STATES)

        # The stop path is RUNNING -> STOPPING -> READY (or -> ERROR). Reset the
        # run values once the run has fully ended; after an ERROR keep them so
        # the operator can retry.
        if state_name in ("RUNNING", "PAUSED"):
            self._run_was_live = True
        elif state_name == "ERROR":
            self._run_was_live = False
        elif state_name in ("READY", "IDLE") and self._run_was_live:
            self._run_was_live = False
            if self._core.session is not None:
                self._core.session.metadata.reset_run_values()
                if self._run_header is not None:
                    self._run_header.refresh()
        if prev_state in _RUN_FOLDER_STATES and state_name not in _RUN_FOLDER_STATES:
            self._live_run_folder = None
        if state_name not in _PI_LOCKED_STATES and not getattr(self, "_start_in_flight", False):
            self._kiosk_run_over()
        self._refresh_run_info()

        if self._pending_external_change:
            if self._run_is_live():
                # READY is set while the stop still holds the experiment lock
                # (is_experiment_busy), and no state callback follows it, so a
                # check made only here would drop the change. Look again once
                # the lock is released.
                self._schedule_external_change_retry()
            else:
                self._apply_external_change()

        # Update toolbar status indicator
        if self._toolbar_status is not None:
            self._toolbar_status.setText(state_name)
            self._toolbar_status.setProperty("statusState", state_name)
            self._toolbar_status.style().unpolish(self._toolbar_status)
            self._toolbar_status.style().polish(self._toolbar_status)

        self._show_status_message(f"State: {state_name}")

        if self._state_label is not None:
            self._state_label.setText(f"State: {state_name}")

        # Surface unsafe-state modal on transition INTO ERROR. Skip if we
        # were already in ERROR (e.g., repeat callback fired by a listener).
        # Only out of a run or a stop: a failed connect (INITIALIZING -> ERROR)
        # drove nothing, and on the Pi this critical notice would swallow the
        # "Failed to connect: <board>" warning that says what actually failed.
        if state_name == "ERROR" and prev_state in ("RUNNING", "PAUSED", "STOPPING"):
            self._notify_user(
                "UNSAFE STATE — Hardware may still be active",
                "The experiment session entered an ERROR state.\n\n"
                "If this happened during or immediately after STOP, one or more "
                "hardware outputs (heater, relay, PWM, valve, motor) may still "
                "be active. Verify the physical state of every output device "
                "before powering down. Check the log for diagnostic details.",
                level="critical",
            )

    @Slot(str, object)
    def _on_core_error(self, source: str, error: Exception) -> None:
        """Handle core errors.

        ``error_occurred`` is kept for backwards compatibility with any
        external subscribers, but the operator-visible path is now the
        explicit ``_notify_user`` call below — previously the signal had
        zero subscribers and every core error vanished into the log.
        """
        self.error_occurred.emit(source, str(error))
        logger.error(f"Error from {source}: {error}")
        # Warning-level rather than critical: not every core error means
        # hardware is in a bad state. The state-change handler above
        # escalates to critical when the session actually enters ERROR.
        self._notify_user(
            f"GLIDER error: {source}",
            describe_failure(
                f"{source} reported an error",
                error,
                next_step="Check the rig is doing what you expect; stop the run if not.",
            ),
            level="warning",
        )

    @Slot(str, object)
    def _on_hardware_connection_change(self, board_id: str, state: BoardConnectionState) -> None:
        """Handle hardware connection state changes.

        Two jobs:
          1. Refresh both hardware readouts (every transition — CONNECTING,
             CONNECTED, DISCONNECTED, ERROR, RECONNECTING). This must run
             unconditionally; previously it was gated behind the disconnect
             path and the dot never turned green on connect.
          2. If the board dropped *during* a running experiment, pause and
             surface the hardware-disconnection dialog.
        """
        # (1) Always refresh the readouts. Every pin device's link_state is
        # derived from its board, so a board moving moves all of their rows.
        self._refresh_hardware_readouts()
        self._refresh_device_link_widgets()

        # (2) Pause-on-drop guard only applies to terminal-failure states
        # reached while an experiment is actually running.
        if state not in (BoardConnectionState.DISCONNECTED, BoardConnectionState.ERROR):
            return

        if not hasattr(self._core, "state"):
            return

        from glider.core.glider_core import SessionState

        if self._core.state != SessionState.RUNNING:
            logger.warning(f"Board {board_id} disconnected (state: {state.name})")
            return

        logger.warning(f"Board {board_id} disconnected during experiment! Pausing...")
        self._run_async(self._core.pause_experiment())
        self._show_hardware_disconnection_dialog(board_id, state)

    @Slot(str, bool, str)
    def _on_node_active_changed(self, node_id: str, active: bool, box: str = "") -> None:
        if not box:
            self._graph_view.set_node_active(node_id, active)
            return
        from glider.gui.styles.colors import box_color_for

        boxes = self._core.flow_engine.box_names()
        self._graph_view.set_node_active(node_id, active, box_color_for(box, boxes))

    @Slot(str)
    def _on_box_finished(self, box: str) -> None:
        """One box of a multi-box run reached its End: say which are left."""
        running = self._core.flow_engine.boxes_running
        if running:
            self._show_status_message(f"{box} finished. Still running: {', '.join(running)}", 15000)
        else:
            self._show_status_message(f"{box} finished. All boxes done.", 15000)

    @Slot(str, object)
    def _on_device_link_change(self, device_id: str, state) -> None:
        """A peripheral's own link moved.

        Repaints every surface that describes that link, and says so out loud
        if it dropped while an experiment was recording. Deliberately does
        *not* pause the run: a ten-second BLE dropout should not end a two-hour
        session, and _show_hardware_disconnection_dialog is modal and stays
        reserved for a board going away.
        """
        self._refresh_hardware_readouts()
        self._refresh_device_link_widgets()

        if state not in (BoardConnectionState.DISCONNECTED, BoardConnectionState.ERROR):
            return

        device = self._core.hardware_manager.get_device(device_id)
        label = getattr(device, "name", device_id) if device is not None else device_id
        logger.warning("Device %s link %s", label, link_status_text(state).lower())

        if not hasattr(self._core, "state"):
            return
        from glider.core.glider_core import SessionState

        if self._core.state != SessionState.RUNNING:
            return
        if state is BoardConnectionState.ERROR:
            # ERROR is the reconnect loop's own terminal give-up state, reached
            # only when a device sets a finite MAX_RECONNECT_ATTEMPTS and
            # retrying is already over, so unlike DISCONNECTED this is not
            # "hang on" -- it is "go and look at this".
            body = (
                f"{label} could not be reconnected and needs attention. "
                "GLIDER has stopped retrying; the experiment has not been paused."
            )
        else:
            body = (
                f"{label} lost its connection during the run. GLIDER is retrying; "
                "the experiment has not been paused."
            )
        self._notify_user(f"{label} disconnected", body, level="warning")

    def _refresh_device_link_widgets(self) -> None:
        """The two surfaces that describe one device's link, repainted in place.

        Neither followed a link change on its own. ``HardwarePanel.refresh_tree``
        runs only from a user action, so the documented behaviour that a dropped
        peripheral's row "moves to Disconnected" was not delivered; and the
        Device Control panel's greyed-button guard was evaluated only at
        device-selection time, so a drop while the panel was open left every
        button live and the label reading Ready.

        Both are targeted refreshes rather than rebuilds, and that is the point.
        ``refresh_tree`` emits ``hardware_changed``, which fans out to
        ``DeviceControlPanel.refresh_devices`` and clears its combo; re-running
        ``_on_device_selected`` would rebuild the argument fields. Either would
        throw away values an operator had typed -- over a link blip they did not
        cause and cannot see.
        """
        for panel in (self._hardware_panel, self._dash_hardware_panel):
            if panel:
                panel.refresh_link_states()
        if self._device_control_panel:
            self._device_control_panel.refresh_link_state()
        # The run panel's rows repaint on a timer only while RUNNING; idle,
        # they kept showing a dead board's devices as connected.
        self._runner_device_controls.refresh_values()
        if self._pi_run_page is not None:
            self._pi_run_page.devices.update_states()

    def _refresh_hardware_readouts(self) -> None:
        """Both readouts of the same rig, refreshed together.

        The strip's dots and the status bar's line describe one thing, and they
        are allowed to say different *amounts* about it -- they are not allowed
        to disagree. Refreshing them from one call is what makes that
        structural: wiring one of them to an event and forgetting the other is
        exactly how the bottom line came to read "Arduino Uno \u2014 Connected"
        beside a red dot.
        """
        self._update_connection_status()
        self._refresh_strip_devices()

    def _update_connection_status(self) -> None:
        """Update the status bar connection indicator.

        Reads ``board.is_connected`` (and ``board.state`` for the transient
        CONNECTING case). The old check probed ``_connected`` / ``connected``
        attributes that don't exist on any BaseBoard subclass, so even when
        this method *was* reached, it always reported "No board".

        **It reports the worst board, not the first healthy one.** The old
        version preferred any connected board and stopped looking, so an Uno up
        and a Pi in ERROR read "Arduino Uno \u2014 Connected" while the strip showed
        a red dot for the Pi. One line cannot describe a mixed rig in full, but
        it must not describe it as healthy: down beats mid-handshake beats up,
        and the boards are named by id, which is what the strip, the logs and
        the disconnection dialog all use.
        """
        if self._conn_dot is None or self._conn_label is None:
            return

        boards = self._core.hardware_manager.boards
        if not boards:
            self._set_connection_readout(colors.ERROR, "No board")
            return

        up, waiting, down = [], [], []
        for board_id, board in boards.items():
            state = getattr(board, "state", None)
            if getattr(board, "is_connected", False):
                up.append((board_id, state))
            elif state in (BoardConnectionState.CONNECTING, BoardConnectionState.RECONNECTING):
                waiting.append((board_id, state))
            else:
                # DISCONNECTED, ERROR -- and anything unrecognised, which is not
                # given the benefit of the doubt here any more than on the strip.
                down.append((board_id, state))

        if down:
            self._set_connection_readout(colors.ERROR, _rig_summary(down, len(boards), "down"))
        elif waiting:
            self._set_connection_readout(
                colors.WARNING, _rig_summary(waiting, len(boards), "connecting")
            )
        else:
            self._set_connection_readout(colors.SUCCESS, _rig_summary(up, len(boards), "connected"))

    def _set_connection_readout(self, colour: str, text: str) -> None:
        """Paint the status bar's dot and write its line."""
        self._conn_dot.setStyleSheet(f"color: {colour}; font-size: 16px;")
        self._conn_label.setText(text)

    def update_status_stats(self, node_count: int, connection_count: int) -> None:
        """Update the node/connection count in the status bar."""
        if self._stats_label is not None:
            self._stats_label.setText(f"{node_count} nodes \u2022 {connection_count} connections")

    def _show_hardware_disconnection_dialog(
        self, board_id: str, state: BoardConnectionState
    ) -> None:
        """Show a dialog when hardware disconnects during an experiment."""
        from PySide6.QtWidgets import QDialog, QHBoxLayout

        dialog = QDialog(self)
        dialog.setWindowTitle("Hardware Disconnected")
        dialog.setMinimumWidth(400)

        layout = QVBoxLayout(dialog)
        layout.setSpacing(16)

        header_layout = QHBoxLayout()
        warning_label = QLabel("Warning")
        warning_label.setStyleSheet(f"font-size: 24px; font-weight: bold; color: {colors.WARNING};")
        header_layout.addWidget(warning_label)

        message = QLabel(
            f"<b>Board '{board_id}' has disconnected.</b><br><br>"
            f"The experiment has been paused. What would you like to do?"
        )
        message.setWordWrap(True)
        header_layout.addWidget(message, 1)
        layout.addLayout(header_layout)

        status_label = QLabel(f"Connection state: {state.name}")
        status_label.setProperty("textRole", "muted")
        layout.addWidget(status_label)

        from PySide6.QtWidgets import QPushButton

        button_layout = QVBoxLayout()
        button_layout.setSpacing(8)

        retry_btn = QPushButton("Retry Connection")
        retry_btn.setMinimumHeight(40)
        retry_btn.clicked.connect(lambda: self._handle_disconnection_retry(dialog, board_id))
        button_layout.addWidget(retry_btn)

        continue_btn = QPushButton("Continue Without Hardware")
        continue_btn.setMinimumHeight(40)
        continue_btn.clicked.connect(lambda: self._handle_disconnection_continue(dialog))
        button_layout.addWidget(continue_btn)

        stop_btn = QPushButton("Stop Experiment")
        stop_btn.setMinimumHeight(40)
        stop_btn.clicked.connect(lambda: self._handle_disconnection_stop(dialog))
        button_layout.addWidget(stop_btn)

        layout.addLayout(button_layout)
        # open(), never exec(): this is reached synchronously from inside an
        # asyncio task step (a board write notices the drop -> _set_state ->
        # same-thread signal -> here, and from retry_connection). A nested
        # exec() loop there makes asyncio refuse to step every other task
        # ("Cannot enter into task ... while another task is being executed"),
        # silently killing the flow, the pause() above and the recorder.
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.open()

    def _handle_disconnection_retry(self, dialog: QDialog, board_id: str) -> None:
        dialog.accept()
        retries = self._reconnect_retries.get(board_id, 0) + 1
        self._reconnect_retries[board_id] = retries

        if retries > self._max_reconnect_retries:
            self._show_status_message(
                f"Max retries reached for {board_id}. Stopping experiment.", 5000
            )
            self._reconnect_retries.pop(board_id, None)
            self._run_async(self._core.stop_experiment())
            return

        self._show_status_message(
            f"Reconnecting to {board_id} (attempt {retries}/{self._max_reconnect_retries})..."
        )

        async def retry_connection():
            try:
                success = await self._core.hardware_manager.connect_board(board_id)
                if success:
                    self._reconnect_retries.pop(board_id, None)
                    self._show_status_message(f"Reconnected to {board_id}. Resuming...", 3000)
                    await self._core.resume_experiment()
                else:
                    self._show_status_message(
                        f"Could not reconnect to {board_id}; check its cable and port", 5000
                    )
                    self._show_hardware_disconnection_dialog(
                        board_id, BoardConnectionState.DISCONNECTED
                    )
            except Exception as e:
                self._show_status_message(
                    f"Reconnecting {board_id} failed ({e}); check its cable and port", 5000
                )
                self._show_hardware_disconnection_dialog(board_id, BoardConnectionState.ERROR)

        self._run_async(retry_connection())

    def _handle_disconnection_continue(self, dialog: QDialog) -> None:
        dialog.accept()
        reply = QMessageBox.warning(
            self,
            "Continue Without Hardware",
            "Continuing without the disconnected hardware may cause errors. Are you sure?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self._run_async(self._core.resume_experiment())

    def _handle_disconnection_stop(self, dialog: QDialog) -> None:
        dialog.accept()
        self._run_async(self._core.stop_experiment())
        self._show_status_message("Experiment stopped", 3000)

    # --- View switching ---

    def _enter_dashboard(self) -> None:
        """Show the operator view (``PAGE_OPERATOR``) and refresh its
        hardware-derived panels, so a hardware change made via the desktop dock
        in Builder mode is reflected on entry. Shared by the Run tab, the menu
        toggle and programmatic switches."""
        self._stack.setCurrentIndex(PAGE_OPERATOR)
        self._move_camera_to_operator_view()
        if self._pi_run_page is not None:
            # No empty camera box: the slot shows only while a stream runs.
            self._pi_run_page.set_camera_visible(self._core.camera_manager.is_streaming)
        # Everything the Builder shows is inside the stack page that just went
        # away -- except the Analysis dock, which is a dock on the window and so
        # is painted over the operator view exactly as the Builder docks used to
        # be (issue #39). It is the only one left, and it is the only one hidden.
        self._hide_analysis_dock()
        if self._dash_hardware_panel:
            self._dash_hardware_panel.refresh_tree()
        self._heal_stale_paint()

    def _toggle_view(self) -> None:
        """F11 / View > Dashboard: to the operator view, or back to the Builder.

        The test is "am I on the operator view?", not "am I on page 0?". Those
        were the same question while the stack held two pages and stopped being
        the same question when it grew to four: from the Landing or Experiment
        page the old form fell through to the else branch and went to the
        Builder, so F11 did nothing visible on Landing and the wrong thing on
        Experiment.
        """
        if self._stack.currentIndex() == PAGE_OPERATOR:
            self.switch_to_builder()
        else:
            self._enter_dashboard()

    def switch_to_builder(self) -> None:
        self._stack.setCurrentIndex(PAGE_BUILDER)
        self._move_camera_to_builder()
        self._restore_analysis_dock()
        self._heal_stale_paint()

    def _hide_analysis_dock(self) -> None:
        """Take the Analysis dock off the operator view, remembering it was up.

        The Builder's panels are inside the stack page, so switching pages is
        all it takes for them; a ``QDockWidget`` is a child of the *window* and
        stays where it is over whatever the stack now shows.
        """
        dock = self._analysis_dock
        if dock is None:
            return
        self._analysis_dock_was_visible = dock.isVisible()
        dock.hide()

    def _restore_analysis_dock(self) -> None:
        """Put it back, but only if it was up when we left.

        Hiding on the way out must not become showing on the way back: a dock
        the operator closed is a decision, and reopening it on every view switch
        would make it un-closable.
        """
        dock = self._analysis_dock
        if dock is None or not self._analysis_dock_was_visible:
            return
        dock.show()

    def changeEvent(self, event) -> None:  # noqa: N802 (Qt override)
        # Maximize/restore reflows the dock areas the same way a dock
        # show/hide does — same stale-hairline risk, same heal.
        if event.type() == QEvent.Type.WindowStateChange:
            self._heal_stale_paint()
        super().changeEvent(event)

    def switch_to_runner(self) -> None:
        self._enter_dashboard()

    def _set_window_size(self, width: int, height: int) -> None:
        self.setMinimumSize(min(width, 480), min(height, 480))
        self.resize(width, height)
        self._show_status_message(f"Window resized to {width}x{height}", 2000)

    def _set_pi_touchscreen_layout(self) -> None:
        """Shrink to the Pi touchscreen size and show the operator view.

        There is nothing to re-tabify any more: the Builder's panels are tabs
        inside its own frame, and 480 px is not a Builder-sized window in any
        case. So this now does the one thing that was ever load-bearing — put
        the window on the surface that fits the screen.
        """
        self.setMinimumSize(480, 480)
        self.resize(480, 800)

        if self._stack is not None:
            self._enter_dashboard()

        self._show_status_message("Pi Touchscreen layout applied", 2000)

    def _set_default_layout(self) -> None:
        """Restore the default desktop layout: both panels open, first tabs."""
        self.resize(1400, 900)

        if self._builder_view is not None:
            for panel in (self._builder_view.left, self._builder_view.right):
                panel.set_expanded(True)
                keys = panel.keys()
                if keys:
                    panel.set_current(keys[0])
            self._sync_panel_actions()

        self._show_status_message("Default layout restored", 2000)

    # --- File operations ---

    def _refuse_while_running(self, action: str) -> bool:
        """True (after telling the user) if an experiment is live or mid-start.

        New/Open clear the flow engine and hardware out from under a run. Runner
        mode says so on the notice bar rather than in a dialog.
        """
        if not self._run_is_live():
            return False
        message = f"Stop the experiment before you {action}."
        if self._view_manager.is_runner_mode:
            self._notify_user("Experiment running", message, level="info")
        else:
            QMessageBox.information(self, "Experiment running", message)
        return True

    def _reset_undo_history(self) -> None:
        """Drop undo/redo commands that refer to the previous graph."""
        self._undo_stack.clear()
        self._update_undo_redo_actions()

    # --- Outside changes to the open file (e.g. an agent via glider-mcp) ---

    def _watch_open_experiment(self) -> None:
        """Watch the open file, its current contents taken as known.

        Called after every open and every save, so GLIDER's own writes are
        never mistaken for outside ones; a session with no file stops it.
        """
        session = self._core.session
        self._file_watcher.watch(session.file_path if session is not None else None)
        self._pending_external_change = False
        self._external_change_bar.hide()
        kiosk = getattr(self, "_kiosk", None)  # tests build windows without __init__
        if kiosk is not None and session is not None and session.file_path:
            # Whatever the kiosk last opened or saved is what the next boot loads.
            kiosk.remember(session.file_path)
        # Every save comes through here; a clean session needs no recovery copy.
        if getattr(self, "_autosave", None) is not None and not (
            session is not None and session.is_dirty
        ):
            self._autosave.discard()

    def _run_is_live(self) -> bool:
        from glider.core.experiment_session import SessionState

        # A Control-tab function run drives hardware with the session IDLE;
        # New/Open, or reconnecting the boards, under it is the same hazard.
        return (
            self._core.state in (SessionState.RUNNING, SessionState.PAUSED)
            or bool(self._core.is_experiment_busy)
            or getattr(self, "_manual_run_busy", False)
        )

    def _on_experiment_changed_externally(self, _path: str) -> None:
        if self._run_is_live():
            # Reloading replaces the flow under the run; wait for it to end.
            self._pending_external_change = True
            self._show_status_message(
                "The experiment file changed outside GLIDER; it will update when the run ends."
            )
            # A start/stop mid-flight or a Control-tab function run ends with
            # no state change to pick the change up; see _retry_external_change.
            self._schedule_external_change_retry(500)
            return
        self._apply_external_change()

    def _apply_external_change(self) -> None:
        if QApplication.activeModalWidget() is not None:
            # A dialog that captured session objects before exec() (preset
            # fields, Save Changes?, …) would write into the session a reload
            # just replaced. Hold the change until the dialog is gone.
            self._pending_external_change = True
            self._schedule_external_change_retry(500)
            return
        self._pending_external_change = False
        session = self._core.session
        if session is not None and session.is_dirty:
            self._external_change_bar.show()
            return
        self._on_reload_external_change()

    def _schedule_external_change_retry(self, delay_ms: int = 0) -> None:
        """Look at a pending outside change again after *delay_ms* (one timer at a time)."""
        if not getattr(self, "_external_change_retry", False):
            self._external_change_retry = True
            QTimer.singleShot(delay_ms, self._retry_external_change)

    def _retry_external_change(self) -> None:
        from glider.core.experiment_session import SessionState

        self._external_change_retry = False
        if not self._pending_external_change:
            return
        if not self._run_is_live():
            self._apply_external_change()
        elif self._core.state not in (SessionState.RUNNING, SessionState.PAUSED):
            # Live only for a moment: a start/stop holding the experiment lock,
            # or a function run. Neither ends with a state callback that would
            # apply the change, so keep looking. A real run is picked up by the
            # state callback when it ends.
            self._schedule_external_change_retry(500)

    def _on_reload_external_change(self) -> None:
        path = self._file_watcher.path
        if path and self._load_experiment_path(path):
            self._show_status_message("Reloaded: the experiment was changed outside GLIDER")

    def _on_keep_own_version(self) -> None:
        self._file_watcher.acknowledge()
        self._external_change_bar.hide()

    # --- Pi kiosk: last experiment, cut-off runs, USB sticks (LL-67/68) ---

    def start_kiosk(self, kiosk, usb_roots: list[Path], *, watch: bool = True) -> None:
        """Turn on the Pi appliance behaviour. Called once, by the runner launch.

        Says if the previous run was cut off, loads the last experiment (unless
        ``--file`` already opened one) and starts watching for USB sticks. It
        never starts a run: after a power cut the experiment loads and waits
        for Start. *kiosk* is a :class:`glider.kiosk.KioskState`; it and
        *usb_roots* are parameters so tests can point both at a temp folder.
        """
        from glider.gui.runner.usb import UsbWatcher

        self._kiosk = kiosk
        self._usb_roots = list(usb_roots)
        run = kiosk.recover_interrupted()
        if run is not None and self._cut_off_bar is not None:
            self._cut_off_bar.show_run(run)
        if self._has_open_experiment():
            kiosk.remember(self._core.session.file_path)  # --file named one
        else:
            last = kiosk.last_experiment()
            if last is not None:
                self._load_kiosk_experiment(last)
        self._usb_watcher = UsbWatcher(self._usb_roots, self)
        self._usb_watcher.files_found.connect(self._on_usb_files)
        self._usb_watcher.poll()  # a stick already in at power-on counts
        if watch:
            self._usb_watcher.start()

    def _on_cut_off_dismissed(self) -> None:
        if self._kiosk is not None:
            self._kiosk.dismiss_interrupted()

    def _load_kiosk_experiment(self, path: Path) -> bool:
        """Open a file the kiosk holds, saying so on the notice bar if it cannot.

        Checked before :meth:`_load_experiment_path`, whose failure path is a
        modal box -- which at power-on would sit on the kiosk with nobody to
        tap it, and nothing loaded behind it.
        """
        try:
            self._zone_config_from_session(self._core.read_session_file(path))
        except Exception as e:  # noqa: BLE001 - any parse failure is the file's
            logger.warning("Could not open the kiosk's experiment %s: %s", path, e)
            self._notify_user(
                "Experiment not loaded",
                f"{path.stem} could not be opened ({e}). Load one from a USB stick.",
                level="warning",
            )
            return False
        if not self._load_experiment_path(str(path)):
            return False
        self._kiosk_fix_recording_dir()
        return True

    def _kiosk_fix_recording_dir(self) -> None:
        """Send runs to the Pi's data folder when the file's folder is not usable here."""
        from glider.kiosk import recording_dir_unusable

        session = self._core.session
        if session is None:
            return
        rec_dir = session.metadata.recording_directory
        if recording_dir_unusable(rec_dir, self._usb_roots):
            logger.info("Recording folder %r is not usable on this Pi; using the default", rec_dir)
            # In memory only, and deliberately not marking the session dirty:
            # the file keeps the folder its author chose for their own PC.
            session.metadata.recording_directory = ""
            self._refresh_run_info()

    def _current_experiment_name(self) -> str:
        session = self._core.session
        if session is None:
            return ""
        if session.metadata.name:
            return session.metadata.name
        return Path(session.file_path).stem if session.file_path else ""

    def _on_usb_files(self, files: list) -> None:
        """A stick with experiments on it went in."""
        if not files:
            return
        state = getattr(self, "_last_session_state", None)
        if self._run_is_live() or state in _PI_LOCKED_STATES:
            # Never interrupt a run; offer the stick when it is over.
            self._usb_offer_pending = True
            self._notify_user(
                "USB stick",
                "Experiments found. You can load one when this run ends.",
                level="info",
            )
            return
        self._offer_usb(files, auto=True)

    def _offer_usb(self, files: list, *, auto: bool) -> None:
        """Load the only file straight away, or let the operator pick.

        *auto* is an insertion with nothing running: one file then loads with no
        question, unless there are unsaved changes it would throw away, or it is
        the very file already loaded (a stick left in across a reboot).
        """
        from glider.gui.runner.usb import UsbPicker

        session = self._core.session
        dirty = bool(session is not None and session.is_dirty)
        if auto and len(files) == 1 and not dirty:
            only = Path(files[0])
            try:
                if self._kiosk is not None and self._kiosk.matches_last(only.read_bytes()):
                    logger.info("USB stick holds the experiment already loaded: %s", only)
                    return
            except OSError:
                pass  # _load_from_usb reports the read failure
            self._load_from_usb(only)
            return
        if self._usb_picker is not None:
            self._usb_picker.close()
        note = "Unsaved changes to the current experiment will be lost." if dirty else ""
        picker = self._usb_picker = UsbPicker(
            [Path(f) for f in files], self._usb_roots, note=note, parent=self
        )
        picker.chosen.connect(self._load_from_usb)
        picker.finished.connect(self._on_usb_picker_closed)
        picker.open()

    def _on_usb_picker_closed(self, _result: int = 0) -> None:
        self._usb_picker = None

    def _load_from_usb(self, path: Path) -> bool:
        """Copy *path* onto the Pi and open the copy; it becomes the last experiment.

        A file that cannot be read or opened leaves the current experiment
        loaded and says why on the notice bar.
        """
        path = Path(path)
        kept = self._current_experiment_name() or "nothing"
        if self._run_is_live():
            self._usb_offer_pending = True
            self._notify_user("Experiment running", "Load it after this run.", level="info")
            return False
        try:
            data = path.read_bytes()
        except OSError as e:
            self._notify_user(
                "USB stick",
                f"Could not read {path.name} ({e.strerror or e}). Still loaded: {kept}.",
                level="warning",
            )
            return False
        if self._kiosk is None:
            return self._load_experiment_path(str(path))
        try:
            staged = self._kiosk.stage(data)
        except OSError as e:
            self._notify_user(
                "USB stick",
                f"Could not copy {path.name} onto the Pi ({e}). Still loaded: {kept}.",
                level="warning",
            )
            return False
        try:
            self._zone_config_from_session(self._core.read_session_file(staged))
        except Exception as e:  # noqa: BLE001 - any parse failure is the file's
            staged.unlink(missing_ok=True)
            logger.warning("USB file %s is not loadable: %s", path, e)
            self._notify_user(
                "Not loaded",
                f"{path.name} is not an experiment GLIDER can open ({e}). Still loaded: {kept}.",
                level="warning",
            )
            return False
        target = self._kiosk.promote(staged, path.name, path)
        if not self._load_experiment_path(str(target)):
            return False
        self._kiosk_fix_recording_dir()
        self._notify_user(
            "Loaded from USB",
            f"{path.stem} is loaded and kept on the Pi. You can take the stick out.",
            level="info",
        )
        return True

    def _kiosk_begin_run(self, folder: Path | None) -> None:
        if getattr(self, "_kiosk", None) is None:  # tests build windows without __init__
            return
        session = self._core.session
        self._kiosk.begin_run(folder, session.file_path if session is not None else None)
        self._kiosk_run_marked = True

    def _kiosk_run_over(self) -> None:
        """The run ended on GLIDER's own terms: clear the marker, offer a waiting stick."""
        if getattr(self, "_kiosk", None) is None:  # tests build windows without __init__
            return
        if self._kiosk_run_marked:
            self._kiosk_run_marked = False
            self._kiosk.end_run()
        if self._usb_offer_pending and not self._run_is_live():
            self._usb_offer_pending = False
            files = self._usb_watcher.files() if self._usb_watcher is not None else []
            if files:
                QTimer.singleShot(0, lambda: self._offer_usb(files, auto=False))

    def _on_new(self) -> bool:
        """Create new experiment. True when a new session was created."""
        if self._refuse_while_running("start a new experiment"):
            return False
        if not self._check_save():
            return False
        self._start_fresh_session()
        return True

    def _start_fresh_session(self) -> None:
        """Replace the experiment with an empty one, and every view with it."""
        self._core.hardware_manager.clear()
        self._core.new_session()
        self._watch_open_experiment()
        self._graph_view.clear_graph()
        self._clear_properties_panel()
        self._reset_undo_history()
        self._zone_config = ZoneConfiguration()
        self._apply_zone_config()
        self.session_changed.emit()
        if self._hardware_panel:
            self._hardware_panel.refresh_tree()
        if self._dash_hardware_panel:
            self._dash_hardware_panel.refresh_tree()
        if self._node_library_panel:
            self._node_library_panel.refresh_flow_functions()
        if self._experiment_dialog:
            self._experiment_dialog.set_session(self._core.session)
        # Same reason as in _load_experiment_path: the Experiment tab's
        # sections hold the session and ZoneConfiguration that were just
        # thrown away.
        self._reset_experiment_page()
        self._fit_pi_graph()

    def _on_open(self) -> None:
        """Open experiment file."""
        if self._refuse_while_running("open another experiment"):
            return
        if not self._check_save():
            return

        was_runner_mode = self._view_manager.is_runner_mode

        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Experiment",
            "",
            "GLIDER Experiments (*.glider);;JSON Files (*.json);;All Files (*)",
        )

        if was_runner_mode:
            self.setWindowFlags(Qt.WindowType.FramelessWindowHint)
            self.showFullScreen()

        if file_path:
            self._load_experiment_path(file_path)

    def _load_experiment_path(self, file_path: str | None, session=None) -> bool:
        """Load ``file_path`` into the window, and report whether it worked.

        Split out of :meth:`_on_open` so the landing page's recent rows can
        open a file without going through a file dialog to name one it already
        knows. The boolean is what the landing page needs: it stays put on a
        failure rather than dropping the user onto an empty Builder and calling
        that "opened".

        *session*, when given, is shown instead of reading *file_path*; crash
        recovery passes the recovered session, with *file_path* its original
        file (None for one that was never saved).
        """
        if self._refuse_while_running("open another experiment"):
            return False
        # Everything that can reject the file is checked before it replaces
        # the open experiment: a bad zone used to raise after the core had
        # switched, leaving a half-replaced window reported as "Failed".
        try:
            if session is None:
                session = self._core.read_session_file(file_path)
            zone_config = self._zone_config_from_session(session)
        except Exception as e:
            logger.exception(f"Failed to open file: {e}")
            QMessageBox.critical(
                self,
                "Open Experiment",
                describe_failure(
                    f"Could not open {Path(file_path).name}",
                    e,
                    next_step="Check it is a GLIDER experiment file and not damaged, "
                    "then open it again.",
                ),
            )
            return False
        try:
            self._core.adopt_session(session, file_path or "recovered experiment")
            self._reset_undo_history()
            self._clear_properties_panel()
            self._populate_hardware_from_session()
            self._populate_graph_from_session()
            self._zone_config = zone_config
            self._apply_zone_config()
            self.session_changed.emit()
            if self._hardware_panel:
                self._hardware_panel.refresh_tree()
            if self._dash_hardware_panel:
                self._dash_hardware_panel.refresh_tree()
            if self._node_library_panel:
                self._node_library_panel.refresh_flow_functions()
                self._node_library_panel.refresh_zones(self._zone_config)
            if self._experiment_dialog:
                self._experiment_dialog.set_session(self._core.session)
            rec_dir = self._core.session.metadata.recording_directory
            if rec_dir:
                self._core.set_recording_directory(Path(rec_dir))
            if file_path:
                self._remember_current_experiment(file_path)
            # The Experiment tab's sections are bound to the session and zone
            # config this load just replaced. Dropping them is what stops the
            # tab editing objects nothing reads any more.
            self._reset_experiment_page()
            self._watch_open_experiment()
            self._fit_pi_graph()
            self._show_status_message(f"Opened: {file_path}")
            return True
        except Exception as e:
            # The core already holds the new file, so the window cannot go
            # back to the old experiment; an empty one at least leaves every
            # view describing what the core holds. Nothing on disk changed.
            logger.exception(f"Failed to open file: {e}")
            self._start_fresh_session()
            QMessageBox.critical(
                self,
                "Open Experiment",
                describe_failure(
                    f"Could not open {Path(file_path).name}",
                    e,
                    next_step="A new, empty experiment is open instead. Nothing on disk "
                    "changed; check the file, then open it again.",
                ),
            )
            return False

    def _remember_current_experiment(self, file_path: str) -> None:
        """Put ``file_path`` at the top of the landing page's recent list.

        Best-effort: a settings backend that will not write costs the recent
        list an entry, and must not cost the user the file they just opened.
        """
        try:
            remember_experiment(file_path, self._settings)
        except Exception:  # pragma: no cover - depends on the settings backend
            logger.debug("Could not record recent experiment", exc_info=True)
            return
        if self._landing_page is not None:
            self._landing_page.refresh_recent()

    def _populate_hardware_from_session(self) -> None:
        """Rebuild the hardware manager from the open session.

        Delegates to the core rather than carrying a second implementation:
        this used to guess the driver from the board id, which turned every
        non-Arduino board into a Raspberry Pi one. The core builds the devices
        too, so adding them again here would hit each one's own pin claim.
        """
        if not self._core.session:
            return

        self._core.populate_hardware_from_session()

    def _refresh_node_subtitles(self) -> None:
        if self._node_editor is not None:
            self._node_editor.refresh_node_subtitles()

    def _populate_graph_from_session(self) -> None:
        """Populate graph view from session flow configuration."""
        if not self._core.session:
            return

        self._graph_view.clear_graph()

        for node_config in self._core.session.flow.nodes:
            try:
                x, y = node_config.position
                node_type = node_config.node_type
                display_name = node_type
                definition_id = None

                if node_type == "ZoneInput":
                    zone_name = (
                        node_config.state.get("zone_name", "Zone") if node_config.state else "Zone"
                    )
                    display_name = f"Zone: {zone_name}"

                category = node_category_for_type(node_type)

                node_item = self._graph_view.add_node(node_config.id, display_name, x, y)
                node_item._category = category
                node_item._header_color = node_item.CATEGORY_COLORS.get(
                    category, node_item.CATEGORY_COLORS["default"]
                )
                node_item._actual_node_type = node_type
                node_item._definition_id = definition_id

                self._node_editor.setup_node_ports(node_item, node_type)
                self._graph_view._connect_port_signals(node_item)

            except Exception as e:
                logger.error(f"Failed to load node {node_config.id}: {e}")

        for conn_config in self._core.session.flow.connections:
            try:
                self._graph_view.add_connection(
                    conn_config.id,
                    conn_config.from_node,
                    conn_config.from_output,
                    conn_config.to_node,
                    conn_config.to_input,
                )
            except Exception as e:
                logger.error(f"Failed to load connection {conn_config.id}: {e}")

        self._node_editor.refresh_node_subtitles()

        logger.info(
            f"Loaded {len(self._core.session.flow.nodes)} nodes and "
            f"{len(self._core.session.flow.connections)} connections from session"
        )

    def _on_save(self) -> bool:
        """Save; True only if the file was written (not failed or cancelled)."""
        if self._core.session and self._core.session.file_path:
            try:
                self._core.save_session()
                self._watch_open_experiment()
                self._refresh_strip_experiment()
                self._show_status_message("Saved")
                return True
            except Exception as e:
                QMessageBox.critical(
                    self,
                    "Save Experiment",
                    describe_failure(
                        "Could not save the experiment",
                        e,
                        next_step="Use File > Save As to save it somewhere else.",
                    ),
                )
                return False
        return self._on_save_as()

    def _on_save_as(self) -> bool:
        was_runner_mode = self._view_manager.is_runner_mode

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Experiment",
            "",
            "GLIDER Experiments (*.glider);;JSON Files (*.json)",
        )

        if was_runner_mode:
            self.setWindowFlags(Qt.WindowType.FramelessWindowHint)
            self.showFullScreen()

        if file_path and not Path(file_path).suffix:
            # Qt's own dialog (the Pi's) does not append the filter's
            # extension, and a bare "exp1" is then hidden by Open's filter.
            file_path += ".glider"
        if file_path:
            try:
                self._core.save_session(file_path)
                self._watch_open_experiment()
                self._refresh_strip_experiment()
                self._remember_current_experiment(file_path)
                self._show_status_message(f"Saved: {file_path}")
                return True
            except Exception as e:
                QMessageBox.critical(
                    self,
                    "Save Experiment",
                    describe_failure(
                        f"Could not save to {file_path}",
                        e,
                        next_step="Choose another folder and save again.",
                    ),
                )
        return False

    # --- Presets ---

    def _ask_preset_fields(self, fields, name: str = "", ask_name: bool = False):
        from glider.gui.dialogs.preset_fields_dialog import PresetFieldsDialog

        dialog = PresetFieldsDialog(list(fields), name=name, ask_name=ask_name, parent=self)
        if dialog.exec() != PresetFieldsDialog.DialogCode.Accepted:
            return None
        return dialog.name() or name, dialog.fields()

    def _on_preset_chosen(self, path: str) -> None:
        if self._refuse_while_running("switch presets") or not self._check_save():
            return
        if self._load_experiment_path(path):
            self._core.session.metadata.reset_run_values()
            self.session_changed.emit()

    def _on_builtin_preset_chosen(self, name: str) -> None:
        """Make the open experiment a *name* one. Its flow and rig stay, so no save prompt."""
        if self._refuse_while_running("switch presets"):
            return
        session = self._core.session
        presets.apply_builtin(session, name)
        # If the open file is one of my presets, it is no longer that preset:
        # detach it, so neither Save nor Edit preset fields (which saves
        # silently) can write the built-in into it. Other files stay attached.
        path = session.file_path
        if path and Path(path).resolve().parent == presets.presets_dir().resolve():
            session.detach_file()
            # Stop watching the preset: an outside edit to it is no longer a
            # change to this experiment, and Reload would load it back over.
            self._watch_open_experiment()
            self._show_status_message(
                f"{name} applied. Your preset {Path(path).name} is unchanged; Save asks where."
            )
        # session_changed refreshes the run header, and its type broadcast
        # reaches the Experiment forms, Session Review and Batch Pose.
        self.session_changed.emit()

    def _on_new_preset(self) -> None:
        if self._refuse_while_running("create a preset"):
            return
        answer = self._ask_preset_fields([], ask_name=True)
        if answer is None:
            return
        name, fields = answer
        if not self._on_new():  # refused, or cancelled at the save prompt
            return
        md = self._core.session.metadata
        md.name = name
        md.run_fields = fields
        md.reset_run_values()
        path = presets.save_preset(self._core.session, name)
        # The session now has a file; watch it as an open or a save would.
        self._watch_open_experiment()
        self._remember_current_experiment(str(path))
        self.session_changed.emit()
        self.switch_to_builder()
        self._show_status_message(f"Created preset {name}. Build its flow, then save.")

    def _on_save_as_preset(self) -> None:
        if self._refuse_while_running("save a preset"):
            return
        from glider.core.experiment_session import ExperimentSession

        md = self._core.session.metadata
        answer = self._ask_preset_fields(
            md.run_fields, name=md.experiment_type or md.name, ask_name=True
        )
        if answer is None:
            return
        name, fields = answer
        # Save a copy so the working session keeps its file path and unsaved
        # edits. Sync first, as a save would, so live device and vision
        # settings are not saved stale.
        self._core.sync_session_for_save()
        copy = ExperimentSession.from_dict(self._core.session.to_dict())
        copy.metadata.run_fields = fields
        path = presets.save_preset(copy, name)
        md.run_fields = fields
        md.reconcile_run_values()
        self._core.session.mark_dirty()
        self.session_changed.emit()
        self._show_status_message(f"Saved preset: {path}")

    def _on_edit_preset_fields(self) -> None:
        if self._refuse_while_running("edit preset fields"):
            return
        md = self._core.session.metadata
        answer = self._ask_preset_fields(md.run_fields, name=md.experiment_type)
        if answer is None:
            return
        _name, md.run_fields = answer
        md.reconcile_run_values()
        self._core.session.mark_dirty()
        if self._core.session.file_path:
            self._on_save()
        self.session_changed.emit()

    def _on_show_presets_folder(self) -> None:
        from PySide6.QtGui import QDesktopServices

        folder = presets.presets_dir()
        folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _check_save(self) -> bool:
        if self._core.session and self._core.session.is_dirty:
            was_runner_mode = self._view_manager.is_runner_mode

            result = QMessageBox.question(
                self,
                "Save Changes?",
                "The current experiment has unsaved changes. Save before continuing?",
                QMessageBox.StandardButton.Save
                | QMessageBox.StandardButton.Discard
                | QMessageBox.StandardButton.Cancel,
            )

            if was_runner_mode:
                self.setWindowFlags(Qt.WindowType.FramelessWindowHint)
                self.showFullScreen()

            if result == QMessageBox.StandardButton.Save:
                # A failed or cancelled save must not discard the work.
                return self._on_save()
            elif result == QMessageBox.StandardButton.Cancel:
                return False

        return True

    # --- Crash recovery (LL-44; see glider.gui.autosave) ---

    def offer_crash_recovery(self) -> bool:
        """Offer the recovery copies a crashed GLIDER left behind. True if one was restored.

        Newest first. Discard deletes a copy and moves to the next; Not Now
        keeps the rest for the next launch. Not on the Pi kiosk, where nothing
        is edited and a modal question has no place.
        """
        if self._view_manager.is_runner_mode:
            return False
        for rec in self._autosave.pending():
            choice = self._ask_restore(rec)
            if choice == autosave.RESTORE:
                return self._restore_recovery(rec)
            if choice == autosave.DISCARD:
                rec.discard()
                continue
            return False
        return False

    def _ask_restore(self, rec: autosave.RecoveryFile) -> str:
        return autosave.ask_restore(self, rec)

    def _restore_recovery(self, rec: autosave.RecoveryFile) -> bool:
        """Open *rec* as unsaved work on its original file. Never writes that file."""
        try:
            session = rec.load_session()
        except Exception as e:
            logger.exception("Could not read recovery file %s", rec.path)
            QMessageBox.critical(self, "Error", f"Could not read the recovery copy: {e}")
            return False
        if not self._check_save():
            return False
        if not self._load_experiment_path(rec.original_path, session=session):
            return False
        # Unsaved, so Save is the user's call and closing asks first.
        self._core.session.mark_dirty()
        # The copy stays until this work is saved or dropped; a second crash
        # before the next autosave tick must not lose it.
        self._autosave.adopt(rec.path)
        if self.is_on_landing():
            self._leave_landing()
        self._show_status_message("Restored unsaved work from a recovery copy. Save to keep it.")
        return True

    # --- Hardware operations ---

    def _on_connect_hardware(self) -> None:
        # Hardware > Connect All, the toolbar's Connect and the palette reach
        # here at any time. Connecting sets every board and device up again,
        # under the flow; the core refuses a recorded run on its own, but not
        # a Control-tab function, which runs with the session IDLE.
        if self._refuse_while_running("connect the hardware"):
            return
        self._run_async(self._connect_hardware_async())

    async def _connect_hardware_async(self) -> None:
        try:
            await self._core.setup_hardware()
            results = await self._core.connect_hardware()
            if self._hardware_panel:
                self._hardware_panel.refresh_tree()
            if self._dash_hardware_panel:
                self._dash_hardware_panel.refresh_tree()
            failed = [k for k, v in results.items() if not v]
            if failed:
                # Non-blocking notification: modal dialogs called from an async
                # coroutine freeze the event loop (especially bad in runner
                # mode on a Pi). _notify_user schedules the dialog for the
                # next tick or routes to the status bar on the runner.
                boards = self._core.hardware_manager.boards
                self._notify_user(
                    "Connection Warning",
                    describe_connect_failures(
                        {k: getattr(boards.get(k), "last_error", None) for k in failed}
                    ),
                    level="warning",
                )
        except Exception as e:
            self._notify_user(
                "Connection Error",
                describe_failure("Could not connect the hardware", e, next_step=CONNECT_NEXT_STEP),
                level="critical",
            )

    def _on_disconnect_hardware(self) -> None:
        # Drops every board out from under a live run; the hardware tree already
        # withholds its per-board Disconnect then. Emergency Stop is the way to
        # cut the outputs mid-run.
        if self._refuse_while_running("disconnect the hardware"):
            return
        self._run_async(self._core.hardware_manager.disconnect_all())

    # --- Camera operations ---

    def _on_camera_settings(self) -> None:
        # Hand the dialog COPIES. It edits its settings objects in place, so
        # passing the live ones let the edit land on the manager's own state
        # before apply/update_settings ever ran — their "did anything change?"
        # checks then compared a value to itself and always said no. Net
        # effect: picking a new CV backend, model, or camera index in this
        # dialog silently never took effect on the running app, while the UI
        # and the saved .glider file both reported the new choice.
        #
        # replace() suffices for CameraSettings (every field is an immutable
        # scalar or tuple); CVSettings needs .copy() because keypoint_names is
        # a list a shallow copy would share.
        cv_before = self._core.cv_processor.settings.to_dict()
        dialog = CameraSettingsDialog(
            camera_settings=replace(self._core.camera_manager.settings),
            cv_settings=self._core.cv_processor.settings.copy(),
            parent=self,
            view_manager=self._view_manager,
            camera_manager=self._core.camera_manager,
            class_names=self._core.cv_processor.class_names,
        )

        dialog.calibration_requested.connect(self._on_camera_calibration)
        dialog.zones_requested.connect(self._on_zones_requested)

        if dialog.exec() == QDialog.DialogCode.Accepted:
            camera_settings = dialog.get_camera_settings()
            # Mid-recording, a new resolution made the writer reject every
            # later frame and a new rate put two rates in one file: the camera
            # keeps its stream settings until the recording ends.
            recorders = (self._core.video_recorder, self._core.multi_video_recorder)
            recording = any(r.state in ACTIVE_STATES for r in recorders)
            refused = self._core.camera_manager.apply_settings(
                camera_settings, allow_restart=not recording
            )
            if refused:
                QMessageBox.warning(
                    self,
                    "Camera Settings",
                    "A recording is running, so these were not changed: "
                    f"{', '.join(sorted(refused))}. Stop the run and set them again.",
                )
            cv_settings = dialog.get_cv_settings()
            try:
                self._core.cv_processor.update_settings(cv_settings)
                if self._camera_panel is not None:
                    self._camera_panel.sync_identity_settings()
                # The vision block is part of the .glider file. Until now it
                # reached the session only at save time, so a change here left
                # the experiment "clean": lost without a prompt on New/Open/
                # quit, and overwritten by an outside-edit reload.
                # Only a real change counts: OK on an untouched dialog must
                # not make a fresh experiment (empty vision block) "unsaved".
                session = self._core.session
                chosen = self._core.cv_processor.settings.to_dict()
                if session is not None and chosen != cv_before and session.vision != chosen:
                    session.set_vision(chosen)
            except Exception as exc:
                # A pose model that will not load raises its own error; say
                # which here rather than leave it to the generic unexpected-
                # error notice.
                logger.exception("Could not apply the Computer Vision settings")
                QMessageBox.warning(
                    self,
                    "Computer Vision",
                    describe_failure(
                        "Could not apply the Computer Vision settings",
                        exc,
                        next_step="Check the model file and settings, then apply them again.",
                    ),
                )

    #: QSettings key for the live camera's arena. The rig's camera stays put
    #: between sessions, so its arena should too.
    _ARENA_KEY = "camera/arena"

    def _on_camera_calibration(self) -> None:
        """Outline the live camera's arena; it supplies the px/mm scale (#212)."""
        from glider.gui.dialogs.arena_dialog import ArenaDialog

        grabbed = CameraFrameProvider(self._core.camera_manager).get_frame()
        if grabbed is None:
            QMessageBox.information(
                self, "Arena", "Connect the camera first: the arena is drawn on a live frame."
            )
            return
        dialog = ArenaDialog(grabbed[0], title="Live camera", parent=self)
        if self._core.calibration is not None:
            dialog.set_arena(self._core.calibration)
        try:
            if dialog.exec() == QDialog.DialogCode.Accepted and dialog.calibration():
                # Persisted before the views hear of it, so a view that fails
                # to update cannot cost the rig its saved arena.
                self._settings.setValue(self._ARENA_KEY, json.dumps(dialog.calibration().to_dict()))
                self._set_camera_arena(dialog.calibration())
                logger.info("Camera arena set: %.2f px/mm", self._core.calibration.pixels_per_mm)
        finally:
            dialog.deleteLater()

    def _set_camera_arena(self, arena) -> None:
        self._core.calibration = arena
        if self._camera_panel is not None:
            self._camera_panel.set_calibration(arena)
            self._camera_panel._preview.set_calibration(arena)
        zone_editor = getattr(self, "_zone_editor", None)
        if zone_editor is not None:
            zone_editor.set_calibration(arena)

    def _restore_camera_arena(self) -> None:
        """The arena saved last session, if there is a readable one."""
        from glider.vision.arena import ArenaCalibration

        raw = self._settings.value(self._ARENA_KEY)
        if not raw:
            return
        try:
            self._core.calibration = ArenaCalibration.from_dict(json.loads(raw))
        except (ValueError, KeyError, TypeError):
            logger.warning("Ignoring an unreadable saved camera arena")

    def _on_zones_requested(self) -> None:
        self._open_zone_dialog(frame=None)

    def _on_video_zones_requested(self, frame) -> None:
        """Open the zone editor on a scrubbed video frame (offline mode)."""
        self._open_zone_dialog(frame=frame)

    def _open_zone_dialog(self, frame=None) -> None:
        dialog = ZoneDialog(
            camera_manager=self._core.camera_manager,
            zone_config=self._zone_config,
            parent=self,
            frame=frame,
            calibration=self._core.calibration,
            settings=self._settings,
        )
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._zone_config = dialog.get_zone_configuration()
            if self._camera_panel:
                self._camera_panel.set_zone_configuration(self._zone_config)
            self._core.cv_processor.set_zone_configuration(self._zone_config)
            self._core.tracking_logger.set_zone_configuration(self._zone_config)
            if hasattr(self._core, "data_recorder"):
                self._core.data_recorder.set_zone_configuration(self._zone_config)
                self._core.data_recorder.set_cv_processor(self._core.cv_processor)

            self._save_zones_to_session()

            if self._node_library_panel:
                self._node_library_panel.refresh_zones(self._zone_config)
            if self._node_editor:
                self._node_editor.set_zone_configuration(self._zone_config)

            # In offline video mode, re-render the scrubbed frame so the newly
            # drawn zones appear immediately on the preview.
            if frame is not None and self._camera_panel:
                self._camera_panel.refresh_scrub_frame()

    # --- Experiment operations ---

    def _on_open_experiment_dialog(self) -> None:
        if self._experiment_dialog is None:
            self._experiment_dialog = ExperimentDialog(
                session=self._core.session,
                parent=self,
                is_touch_mode=self._view_manager.is_runner_mode,
            )
            self._experiment_dialog.metadata_changed.connect(self._on_experiment_metadata_changed)
            self._experiment_dialog.edit_subject_requested.connect(self._on_edit_subject)
            self._experiment_dialog.recording_directory_changed.connect(
                self._on_recording_directory_changed
            )
        else:
            self._experiment_dialog.set_session(self._core.session)

        self._experiment_dialog.show()
        self._experiment_dialog.raise_()
        self._experiment_dialog.activateWindow()

    def _on_new_custom_device(self) -> None:
        """Open the no-code custom device builder; refresh on save."""
        from glider.gui.dialogs.custom_device_dialog import CustomDeviceDialog

        dialog = CustomDeviceDialog(parent=self)
        if dialog.exec():
            # The new type is registered in DEVICE_REGISTRY and appears the next
            # time Add Device is opened.
            self._show_status_message(
                f"Custom device '{dialog.device_name}' created — add it with "
                "Add Device in the Hardware panel",
                5000,
            )

    def _on_open_plugins(self) -> None:
        """Open the plugin browser. Non-modal: an install takes minutes.

        Before ``discover_plugins`` has run there is no manager, and opening a
        window then would list nothing — which reads as a broken index rather
        than a cold start. Say so instead.
        """
        if self._core.plugin_manager is None:
            QMessageBox.information(
                self,
                "Plugins",
                "The plugin system has not started yet. Finish loading the "
                "session and try again.",
            )
            return

        if self._plugins_dialog is not None:
            self._plugins_dialog.raise_()
            self._plugins_dialog.activateWindow()
            return
        if self._plugins_task is not None and not self._plugins_task.done():
            # The catalogue fetch takes seconds and the menu stays clickable
            # throughout, so without this three clicks are three windows and
            # three fetches.
            return

        # Lazy import, as with the other tool windows: keeps startup free of the
        # dialog and its registry/installer imports until the menu is used.
        from glider.gui.dialogs.plugin_manager_dialog import PluginManagerDialog

        # Keep the task and read its result. A bare `ensure_future` is the exact
        # hazard the dialog's own `_spawn` documents: asyncio holds only a weak
        # reference, and an exception with nobody to raise to becomes a GC-time
        # log line the user never sees.
        task = asyncio.ensure_future(
            PluginManagerDialog.open_for(parent=self, plugin_manager=self._core.plugin_manager)
        )
        self._plugins_task = task
        task.add_done_callback(self._on_plugins_window_ready)

    def _on_plugins_window_ready(self, task) -> None:
        """Take delivery of the Plugins window, or say why there isn't one."""
        self._plugins_task = None
        try:
            dialog = task.result()
        except asyncio.CancelledError:
            return
        except Exception as exc:
            logger.exception("Opening the Plugins window failed")
            QMessageBox.warning(
                self,
                "Plugins",
                describe_failure("The Plugins window could not be opened", exc),
            )
            return

        if dialog is None:
            # `open_for` already told the user why.
            return
        self._plugins_dialog = dialog
        dialog.finished.connect(self._on_plugins_window_closed)
        # An install registers its nodes in place; the library lists them only
        # when asked, so without this they appeared only after a restart (#205).
        dialog.plugins_changed.connect(self._on_plugins_changed)

    def _on_plugins_changed(self) -> None:
        if self._node_library_panel is not None:
            self._node_library_panel.refresh_plugin_nodes()

    def _on_plugins_window_closed(self, _result: int = 0) -> None:
        self._plugins_dialog = None

    def _on_open_analysis_panel(self, directory: str) -> None:
        """Open (or reuse) the Analysis dock and load a finished recording.

        Wired to CameraPanel.analysis_requested — fired when the operator
        clicks "Open in Analysis panel" after a video tracking run.
        """
        from glider.gui.panels.analysis import AnalysisPanel

        if self._analysis_dock is None:
            self._analysis_panel = AnalysisPanel()
            self._analysis_dock = QDockWidget("Analysis", self)
            self._analysis_dock.setWidget(self._analysis_panel)
            self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self._analysis_dock)

        if not self._analysis_panel.load_recording(Path(directory)):
            from PySide6.QtWidgets import QMessageBox

            QMessageBox.warning(
                self,
                "Analysis",
                f"No GLIDER recording was found in:\n{directory}\n\n"
                "Pick the run folder that holds the recording's CSV files.",
            )
            return

        self._analysis_dock.show()
        self._analysis_dock.raise_()

    def _on_experiment_metadata_changed(self) -> None:
        # The other forms first, sparing the one being typed in: ``sender()``
        # is that form (None if called directly). Then mark it dirty through
        # the session, so the unsaved marker hears about it; by then the type
        # is already broadcast and the change signal's own broadcast is a no-op.
        self._broadcast_experiment_type(origin=self.sender())
        self._core.session.mark_dirty()
        self._refresh_strip_experiment()

    def _experiment_type(self) -> str:
        """The open experiment's type: the one value every window shares."""
        session = self._core.session
        return getattr(getattr(session, "metadata", None), "experiment_type", "") or ""

    def _broadcast_experiment_type(self, origin=None) -> None:
        """Bring every view of the type up to date, once per actual change.

        The run header's picker, the Experiment tab's form and the Experiment >
        Settings dialog each show the type, so each is refreshed -- except
        *origin*, the form the edit was typed in: refreshing that one mid-keystroke
        would reset its cursor, and it already shows what was typed. The tool
        windows hear it through ``experiment_type_changed``.
        """
        current = self._experiment_type()
        if current == self._last_experiment_type:
            return
        # Set first: a refresh below can write back and land here again.
        self._last_experiment_type = current
        for view in (self._run_header, self._experiment_details, self._experiment_dialog):
            if view is not None and view is not origin:
                view.refresh()
        self.experiment_type_changed.emit(current)

    def _set_experiment_type(self, experiment_type: str) -> None:
        """The one writer for the shared type outside the Experiment forms."""
        session = self._core.session
        if session is None or session.metadata.experiment_type == experiment_type:
            return
        session.metadata.experiment_type = experiment_type
        session.mark_dirty()
        self._broadcast_experiment_type()

    def _on_recording_directory_changed(self, directory: str) -> None:
        if directory:
            self._core.set_recording_directory(Path(directory))

    def _on_edit_subject(self, subject_id: str) -> None:
        subject = None
        if subject_id:
            subject = self._core.session.metadata.get_subject(subject_id)

        dialog = SubjectDialog(
            subject=subject,
            parent=self._experiment_dialog if self._experiment_dialog else self,
            is_touch_mode=self._view_manager.is_runner_mode,
        )

        if dialog.exec() == QDialog.DialogCode.Accepted:
            new_subject = dialog.get_subject()
            if subject_id and subject:
                metadata = self._core.session.metadata
                for i, s in enumerate(metadata.subjects):
                    if s.id == new_subject.id:
                        metadata.subjects[i] = new_subject
                        break
            else:
                self._core.session.metadata.add_subject(new_subject)
            self._core.session.mark_dirty()

            # Every view of the subject list, not only Experiment > Settings:
            # the Animals page on the Experiment tab is a separate editor, and
            # refreshing just the menu dialog is why a subject added there
            # was saved but never appeared (LL-59).
            for view in (self._experiment_details, self._experiment_dialog):
                if view is not None:
                    view.refresh()

    def _load_zones_from_session(self) -> None:
        if not self._core.session:
            return
        self._zone_config = self._zone_config_from_session(self._core.session)
        self._apply_zone_config()

    @staticmethod
    def _zone_config_from_session(session) -> ZoneConfiguration:
        """Build a fresh zone configuration from *session*'s zones block.

        Raises on a zone it cannot read (an unknown shape, say), without
        touching the configuration in use; :meth:`_apply_zone_config` hands the
        new object to every reader.
        """
        from glider.vision.zones import Zone

        config = ZoneConfiguration()
        session_zones = session.zones
        if session_zones.zones:
            config.zones = [Zone.from_dict(zone_dict) for zone_dict in session_zones.zones]
            config.config_width = session_zones.config_width
            config.config_height = session_zones.config_height
        return config

    def _save_zones_to_session(self) -> None:
        if not self._core.session:
            return

        self._core.session.zones.zones = [zone.to_dict() for zone in self._zone_config.zones]
        self._core.session.zones.config_width = self._zone_config.config_width
        self._core.session.zones.config_height = self._zone_config.config_height
        self._core.session._mark_dirty()

    # --- Run operations ---

    @Slot()
    def _on_start_clicked(self) -> None:
        self._run_async(self._start_async())

    # --- Dry run ---

    def _on_dry_run_clicked(self) -> None:
        """Start a dry run of the flow on the canvas, or stop the one going."""
        running = getattr(self, "_dry_run", None)
        if running is not None and running.running:
            running.stop()
            return
        if self._core.state.name not in ("IDLE", "READY"):
            self._show_status_message("Dry run is for a stopped experiment", 4000)
            return
        if getattr(self, "_graph_view", None) is None or self._core.session is None:
            return

        from glider.gui.node_graph.dry_run import DryRun, plan_walk

        session = self._core.session

        def function_name(node_id: str) -> str:
            config = session.get_node(node_id)
            return ((config.state or {}).get("function_name") or "") if config else ""

        order = plan_walk(self._graph_view.nodes, self._graph_view.connections, function_name)
        if not order:
            self._show_status_message(
                "Nothing to walk: add a Start Experiment node and wire it up", 5000
            )
            return

        self.switch_to_builder()  # the walk is on the Dashboard's canvas
        dry_run = DryRun(self._graph_view, order, parent=self)
        dry_run.stepped.connect(self._on_dry_run_step)
        dry_run.finished.connect(self._on_dry_run_finished)
        self._dry_run = dry_run
        self._set_dry_running(True)
        dry_run.start()

    def _on_dry_run_step(self, index: int, total: int, node_id: str) -> None:
        item = self._graph_view.nodes.get(node_id) if self._graph_view else None
        name = item.title if item is not None else node_id
        self._show_status_message(f"Dry run {index}/{total}: {name}", 0)

    def _on_dry_run_finished(self) -> None:
        self._set_dry_running(False)
        self._show_status_message("Dry run finished", 3000)

    def _set_dry_running(self, running: bool) -> None:
        action = getattr(self, "_dry_run_action", None)
        if action is not None:
            action.setText("Stop &Dry Run" if running else "&Dry Run")
        view = getattr(self, "_graph_view", None)
        if view is not None:
            view.set_dry_running(running)

    @Slot()
    def _on_pause_clicked(self) -> None:
        self._run_async(self._core.pause_experiment())

    @Slot()
    def _on_resume_clicked(self) -> None:
        self._run_async(self._core.resume_experiment())

    def _refresh_run_health(self) -> None:
        """Feed the camera overlay: preview fps, frames dropped, REC.

        Only while the Run page is on screen: nobody can see the overlay
        otherwise, and the poll has no business reading the recorders then.
        """
        if self._dashboard_view is None or not self._dashboard_view.isVisible():
            return
        fps = self._camera_panel.current_fps() if self._camera_panel is not None else None
        dropped = self._core.video_recorder.frames_dropped + sum(
            self._core.multi_video_recorder.frames_dropped.values()
        )
        recording = (
            bool(self._core.data_recorder.is_recording)
            and getattr(self, "_last_session_state", None) == "RUNNING"
        )
        lagging = bool(self._camera_panel is not None and self._camera_panel._cv_lagging)
        self._dashboard_view.set_health(fps, dropped, recording, lagging)

    def _run_base_dir(self) -> Path:
        from glider.first_run import default_data_dir

        rec_dir = self._core.session.metadata.recording_directory
        return Path(rec_dir) if rec_dir else default_data_dir()

    def _preset_slug(self) -> str:
        md = self._core.session.metadata
        return presets.slugify(md.experiment_type or md.name)

    def _prepare_run_folder(self) -> Path | None:
        """Create this run's numbered folder; None only when there is no session.

        Every run gets one, run fields or not (#226). A flat recording folder
        piles every run's CSVs, videos and keypoints into one place, and the
        analysis side already expects one folder per recording.
        """
        session = self._core.session
        if session is None:
            return None
        md = session.metadata
        values = [md.run_values.get(f.key, "") for f in md.run_fields if f.required]
        for attempt in range(2):
            folder = presets.run_folder(
                self._run_base_dir(), self._preset_slug(), values, date.today()
            )
            try:
                folder.mkdir(parents=True, exist_ok=False)
                return folder
            except FileExistsError:
                # Lost a race with another window: recompute the number once.
                if attempt:
                    raise

    def _refresh_run_info(self) -> None:
        if self._run_header is None or self._core.session is None:
            return
        md = self._core.session.metadata
        if not md.run_fields:
            self._run_header.set_run_info(None, "")
            return
        live = self._live_run_folder
        if live is not None and getattr(self, "_last_session_state", None) in _LIVE_STATES:
            # Recording: show this run's folder, not the next one.
            match = re.search(r"_run(\d+)$", live.name)
            self._run_header.set_run_info(int(match.group(1)) if match else None, str(live))
            return
        base, slug, today = self._run_base_dir(), self._preset_slug(), date.today()
        values = [md.run_values.get(f.key, "") for f in md.run_fields if f.required]
        folder = presets.run_folder(base, slug, values, today)
        self._run_header.set_run_info(presets.next_run_number(base, slug, today), str(folder))

    def _apply_recording_directory(self) -> Path | None:
        """Point every recorder at this run's folder and return it.

        ``set_recording_directory`` is sticky, so this always sets it: a run
        must never write into the folder the previous run left behind.
        """
        folder = self._live_run_folder = self._prepare_run_folder()
        if folder is not None:
            self._core.set_recording_directory(folder)
        return folder

    async def _start_async(self) -> None:
        # A manual function run briefly forces the flow engine RUNNING to gate
        # exec propagation; starting a real experiment on top of that would make
        # FlowEngine.start() early-return and never run the flow. Refuse instead.
        if self._manual_run_busy:
            self._notify_user(
                "Function running",
                "A function is running on the Control tab. Let it finish before starting.",
                level="warning",
            )
            return
        # F5, Run > Start and the toolbar all land here, past the Start
        # button's own gating, so check again. Commit a half-typed tag first.
        if self._run_header is not None:
            self._run_header.commit_pending()
        if self._core.state.name == "PAUSED":
            await self._core.resume_experiment()  # a paused run keeps its folder
            return
        if self._core.state.name not in ("IDLE", "READY"):
            return  # already live: must not make a folder or move the recorders
        if getattr(self, "_start_in_flight", False) or self._core.is_experiment_busy:
            # A start (or stop) is mid-flight: the state stays IDLE/READY while
            # the first Start connects hardware, so a double tap or a second F5
            # got this far, made a second run folder, pointed the recorders at
            # it and then failed on the lock -- clearing the live folder and
            # splitting one run's files across two. The window's own flag
            # covers the moment before the core takes its lock, which with the
            # flow loop on its own thread happens a hop later.
            self._show_status_message("The experiment is already starting", 3000)
            return
        readiness = compute_readiness(self._core)
        if readiness.missing_field:
            self._notify_user(
                "Missing details", f"Fill in {readiness.missing_field} to start.", level="warning"
            )
            return
        if readiness.identity_message:
            self._notify_user("Animals", readiness.identity_message, level="warning")
            return
        folder = None
        self._start_in_flight = True
        try:
            folder = self._apply_recording_directory()
            self._kiosk_begin_run(folder)
            await self._core.start_experiment()
        except Exception as e:
            self._live_run_folder = None
            if folder is not None:
                try:
                    folder.rmdir()  # a failed start must not use up a run number
                except OSError:
                    pass  # not empty or already gone; leaving it is harmless
            # Non-blocking: avoid freezing the qasync loop during start.
            self._notify_user(
                "Start Error",
                describe_failure(
                    "The experiment could not start",
                    e,
                    next_step="Check the hardware is connected in the Hardware panel, "
                    "then press Start again.",
                ),
                level="critical",
            )
        finally:
            self._start_in_flight = False
            if self._core.state.name not in _PI_LOCKED_STATES:
                self._kiosk_run_over()  # the start failed, or the run already ended

    async def _rehearse_async(self, path: str) -> None:
        """Start the experiment if it is not running, then play *path* through it.

        Zone Input and Behavior Input only listen while the experiment runs, so
        a rehearsal of a stopped one played the video to nobody.
        """
        if self._rehearsal_starting:
            return  # a second click while the first is still starting the run
        self._rehearsal_starting = True
        try:
            started_here = self._core.state.name in ("IDLE", "READY")
            if self._core.state.name != "RUNNING":
                # The video stands in for the camera, so record its tracking
                # even with no camera connected.
                self._core.rehearsal_feed = True
                try:
                    await self._start_async()  # resumes a paused run; says why on failure
                finally:
                    self._core.rehearsal_feed = False
            if self._core.state.name != "RUNNING":
                self._demo_run_pending = False
                return
            if getattr(self, "_demo_run_pending", False):
                self._demo_run_folder = self._live_run_folder
            self._rehearsal_started_run = started_here
            # Node start()s run as tasks the flow engine just scheduled; let
            # them subscribe before the first frame arrives.
            await asyncio.sleep(0)
            if not self._camera_panel.begin_rehearsal(path):
                await self._end_rehearsal_async()
        finally:
            self._rehearsal_starting = False

    async def _end_rehearsal_async(self) -> None:
        """Stop the run a rehearsal started; one the operator started is theirs."""
        started_here, self._rehearsal_started_run = self._rehearsal_started_run, False
        if started_here and self._core.state.name == "RUNNING":
            await self._stop_async()
        if getattr(self, "_demo_run_pending", False):  # tests build windows without __init__
            self._demo_run_pending = False
            folder, self._demo_run_folder = self._demo_run_folder, None
            self._finish_demo(folder)

    @Slot()
    def _on_stop_clicked(self) -> None:
        self._run_async(self._stop_async())

    async def _stop_async(self) -> None:
        try:
            await self._core.stop_experiment()
        except Exception as e:
            # Non-blocking: avoid freezing the qasync loop during stop.
            self._notify_user(
                "Stop Error",
                describe_failure(
                    "The experiment did not stop cleanly",
                    e,
                    next_step="Check every output device is off (use Emergency Stop if "
                    "not) before touching the rig.",
                ),
                level="critical",
            )

    @Slot()
    def _on_emergency_stop(self) -> None:
        self._run_async(self._core.emergency_stop())

    async def _drive_action(self, dev_id, action, *value):
        """Drive any device action from the generated runner controls.

        Routes through ``execute_action`` — the one chokepoint that clamps the
        value to the action's declared range and serializes commands per device.
        ``value`` is empty for a no-value command action.
        """
        dev = self._core.hardware_manager.get_device(dev_id)
        if dev is None:
            self._runner_device_controls.on_action_failed(
                dev_id, action, f"{dev_id} is no longer available; reload the experiment"
            )
            return
        try:
            await dev.execute_action(action, *value)
            self._runner_device_controls.on_action_succeeded(dev_id, action, *value)
        except Exception as e:  # noqa: BLE001
            self._runner_device_controls.on_action_failed(
                dev_id, action, f"{action} failed ({e}); check {dev_id} is connected"
            )

    def _surface_load_warnings(self) -> None:
        """Show out-of-range-at-load warnings (D11) on the runner status strip."""
        warnings = self._core.flow_engine.consume_load_warnings()
        if not warnings:
            return
        msg = warnings[0]
        if len(warnings) > 1:
            msg = f"{msg}  (+{len(warnings) - 1} more)"
        self._runner_device_controls.show_status(msg, level="warn")

    async def _drive_read(self, dev_id, action):
        dev = self._core.hardware_manager.get_device(dev_id)
        if dev is None:
            self._runner_device_controls.show_status(f"{dev_id} is no longer available")
            return
        try:
            value = await dev.execute_action(action)
            self._runner_device_controls.set_read_value(dev_id, action, str(value))
        except Exception as e:  # noqa: BLE001
            self._runner_device_controls.show_status(
                f"Could not read {dev_id} ({e}); check it is connected"
            )

    async def _run_function_async(self, start_node_id: str) -> None:
        """Run a graph function from a Runner Functions button.

        Rebuilds the graph from the session, optionally prompts
        for a parameter (e.g. N revolutions), then runs the function through the
        flow engine's shared single-in-flight runner. Exec-flow propagation is
        gated on ``FlowState.RUNNING``, so the engine is briefly forced RUNNING
        for the duration and restored after — this does not start a recorded
        experiment or change session state.
        """
        from glider.core.experiment_session import SessionState
        from glider.core.flow_loop import post_to_loop
        from glider.core.graph_functions import find_run_param

        if self._manual_run_busy:
            self._runner_device_controls.show_status("A function is already running", level="info")
            return
        # A real experiment and a manual run both drive the engine's exec gate;
        # they must not overlap. Refuse if one is live or mid-start/stop.
        if self._core.state in (SessionState.RUNNING, SessionState.PAUSED) or (
            self._core.is_experiment_busy
        ):
            self._runner_device_controls.show_status(
                "Stop the experiment before running a function manually"
            )
            return
        if not self._core.hardware_manager.is_any_board_connected():
            self._runner_device_controls.show_status("Connect hardware to run a function")
            return

        self._manual_run_busy = True
        engine = self._core.flow_engine
        try:
            # Rebuild from the session every time: an engine graph left over
            # from the last load/Start would run the function as it was then,
            # not as edited since. Nothing is running (checked above).
            self._core.setup_flow()
            if engine.get_node(start_node_id) is None:
                self._runner_device_controls.show_status("That function is no longer in the graph")
                return

            # Optional touchscreen parameter (e.g. revolutions/counts target),
            # injected onto the live node after setup so it drives this run.
            param = find_run_param(start_node_id, self._core.session.flow)
            if param is not None and not self._prompt_run_param(engine, param):
                return  # operator cancelled the prompt

            self._runner_device_controls.set_function_running(start_node_id, True)
            try:
                # run_function() flips the engine to RUNNING and back on the
                # flow loop thread when that is on (core/flow_loop.py), so the
                # timeout callback posts its widget update back here.
                gui_loop = asyncio.get_running_loop()
                completed = await engine.run_function(
                    start_node_id,
                    on_timeout=lambda: post_to_loop(
                        gui_loop,
                        lambda: self._runner_device_controls.show_status(
                            "Function is unresponsive — cancelled", level="warn"
                        ),
                    ),
                )
                if completed:
                    self._runner_device_controls.clear_status()
            finally:
                self._runner_device_controls.set_function_running(start_node_id, False)
        except Exception as e:  # noqa: BLE001
            self._runner_device_controls.show_status(
                f"The function stopped with an error ({e}); check the devices it uses"
            )
        finally:
            self._manual_run_busy = False

    def _prompt_run_param(self, engine, param) -> bool:
        """Prompt for a run parameter and inject it onto the live node.

        Returns True to proceed with the run, False if the operator cancelled.
        """
        from PySide6.QtWidgets import QInputDialog

        value, ok = QInputDialog.getInt(
            self, param.label, f"{param.label}:", param.value, 1, 1_000_000
        )
        if not ok:
            return False
        target = engine.get_node(param.node_id)
        if target is not None and hasattr(target, "_state"):
            target._state[param.state_key] = value
        return True

    def _on_help(self) -> None:
        dialog = HelpDialog(self)
        dialog.exec()

    def check_for_updates(self, *, silent: bool = False) -> None:
        """Trigger a release check.

        ``silent=True`` is used by the post-launch timer in ``__main__`` — it
        only prompts if a newer version exists and the user hasn't skipped it.
        ``silent=False`` is bound to Help → Check for Updates… and always
        surfaces some feedback (up-to-date, error, or update-available).
        """
        self._update_checker.check(silent=silent)

    # --- Onboarding tour ---

    def tour_targets(self) -> dict[str, QWidget | None]:
        """Registry mapping tour step keys to live widgets to spotlight.

        Values may be None (e.g. in runner mode the Builder's panels are not
        built); the tour renders those steps centered with no spotlight rather
        than failing.
        """
        # The canvas's Dry run button. This used to be the toolbar's Start, but
        # that toolbar is never built any more, so the step spotlit nothing.
        graph = getattr(self, "_graph_view", None)
        dry_run_btn = graph._overlay.dry_run_btn if graph is not None else None
        landing = getattr(self, "_landing_page", None)
        return {
            "landing": landing.findChild(QFrame, "landingCard") if landing is not None else None,
            "experiment_page": getattr(self, "_experiment_page", None),
            "tab_bar": getattr(self, "_tab_bar", None),
            "run_page": getattr(self, "_operator_view", None),
            "tools_page": getattr(self, "_tools_page", None),
            "node_library": self._node_library_panel,
            "dock_tabs": self._panel_tab_strip("left"),
            "canvas": getattr(self, "_graph_view", None),
            "hardware": self._hardware_panel,
            "properties": self._properties_host,
            "camera": self._camera_panel,
            "run": dry_run_btn,
        }

    def _panel_tab_strip(self, side: str) -> QWidget | None:
        """One side panel's row of tab buttons, for the tour to spotlight.

        Found by the objectName ``SidePanel`` publishes rather than by reaching
        into the panel's internals.
        """
        shell = self._shell()
        if shell is None:
            return None
        panel = shell.left if side == "left" else shell.right
        return panel.findChild(QFrame, "sidePanelTabs")

    def _start_tour(self) -> None:
        """Launch the interactive walkthrough (Help ▸ Replay Tutorial)."""
        from glider.gui.onboarding import start_tour

        # The overlay covers the whole window, Stop included, until Skip / Esc.
        # (No core yet means nothing can be running: first-run can get here early.)
        if getattr(self, "_core", None) is not None and self._refuse_while_running(
            "replay the tutorial"
        ):
            return
        # The walkthrough moves through every page; put the person back on the
        # one they were on when it ends, rather than stranding them on Tools.
        # A replay started mid-tour keeps the page the first one started from.
        stack = getattr(self, "_stack", None)
        if getattr(self, "_active_tour", None) is None and stack is not None:
            self._page_before_tour = stack.currentIndex()
        tour = start_tour(self)
        # Lab Setup follows the walkthrough rather than racing it. Gating on the
        # flag alone would never fire: nothing else asks after the tour resolves,
        # and asking any earlier puts a modal form over the spotlight.
        tour.finished.connect(self._on_tour_finished)

    def _on_tour_finished(self) -> None:
        """Return to the starting page and offer the one-time lab setup."""
        # Deferred: a replay started mid-tour finishes this one before it
        # registers itself, and must not have the page yanked out from under it.
        QTimer.singleShot(0, self._restore_page_after_tour)
        # Deferred a tick: the overlay is deleteLater'd, and a replay started
        # from the Tutorial button finishes the previous tour before registering
        # itself, so an immediate offer could land on top of the new one.
        QTimer.singleShot(0, self.offer_lab_setup_once)

    def _restore_page_after_tour(self) -> None:
        """Go back to the page the walkthrough started from, once none is running."""
        if getattr(self, "_active_tour", None) is not None:
            return  # a replay took over; it restores at its own end
        page = getattr(self, "_page_before_tour", None)
        self._page_before_tour = None
        stack = getattr(self, "_stack", None)
        if page is None or stack is None:
            return
        if page == PAGE_LANDING:
            self._show_landing()
        else:
            stack.setCurrentIndex(page)

    def offer_lab_setup_once(self, settings: QSettings | None = None) -> bool:
        """Show the lab setup form the first time, and never again.

        Returns True if it was shown. Called from three places, because no one
        of them reaches everyone:

        * **At launch.** The only path that reaches an existing install, whose
          walkthrough was finished long ago and will never resolve again.
        * **When the walkthrough resolves.** On a fresh install the launch-time
          offer comes due inside the welcome dialog's nested event loop, where
          the first-run gate turns it away.
        * **When the welcome resolves without starting a tour**
          (:func:`glider.first_run.run_first_run_if_needed`). Otherwise the
          fresh install that declines the tour gets no offer at all that
          session -- and someone who skips the tour is exactly the person who
          later cannot find these fields.

        The flag is recorded *before* the dialog opens, so every way out of it
        -- Done, Skip, Esc, the window close button, even a crash -- counts as
        seen. Recording only on ``QDialog.Accepted`` would re-ask at every launch
        until something was typed in, which is how a skippable form becomes a
        nag and how junk treatment groups get entered to make it go away. It is
        also what keeps the two call sites from double-offering in one session:
        whichever runs first closes the gate.
        """
        from glider.first_run import is_first_run

        s = settings if settings is not None else self._settings
        if lab_setup_complete(s):
            return False
        # Not on the Pi runner: a 480px touch surface with no menu bar, where a
        # modal form of five editable lists is the wrong shape entirely. Left
        # deliberately unreachable there rather than overlooked -- the runner's
        # vocabulary is whatever the desktop side already defined.
        if self._view_manager.is_runner_mode:
            return False
        # Not while the first-launch welcome is still up: this fires from a
        # timer inside that dialog's own nested event loop.
        if is_first_run(s):
            return False
        # Not over the walkthrough -- a modal form covers the very widget the
        # spotlight is pointing at.
        if getattr(self, "_active_tour", None) is not None:
            return False

        s.setValue(LAB_SETUP_COMPLETE_KEY, True)
        self._on_lab_setup()
        return True

    def _on_lab_setup(self) -> None:
        """Open the lab vocabulary form (Experiment ▸ Lab Setup...).

        Unconditional: the person doing first launch is often not the person who
        knows the lab's strains, so this is how that knowledge gets in after the
        one-time offer has already been answered.
        """
        from glider.gui.dialogs.lab_setup_dialog import LabSetupDialog

        dialog = LabSetupDialog(
            parent=self,
            is_touch_mode=self._view_manager.is_runner_mode,
        )
        dialog.exec()

    def _on_gpu_check(self) -> None:
        """Show accelerator diagnostics (the Tools tab's Device Check).

        Reuses the pose subsystem's device utilities so the report matches what
        inference resolves at runtime (CUDA > MPS > CPU). Works — and is worth
        opening — even without torch, where it reports what's missing.
        """
        try:
            from glider.vision.pose.device import diagnose, format_gpu_info, resolve_device
        except Exception as e:  # pragma: no cover - only on a broken vision install
            QMessageBox.warning(
                self,
                "Device Check",
                describe_failure(
                    "GPU diagnostics are unavailable",
                    e,
                    next_step='The vision install looks broken: run pip install "glider[vision]".',
                ),
            )
            return

        marks = {"ok": "✓", "warn": "⚠", "fail": "✗", "info": "·"}
        lines = [format_gpu_info(), ""]
        lines += [
            f"{marks.get(status, '?')} {check}: {detail}" for check, status, detail in diagnose()
        ]
        try:
            selected = resolve_device(None)
        except Exception as e:
            selected = f"unavailable ({e.__class__.__name__})"
        lines += ["", f"Inference will use: {selected}"]

        box = QMessageBox(self)
        box.setWindowTitle("Device Check")
        box.setIcon(QMessageBox.Icon.Information)
        box.setText("GLIDER GPU / device check")
        box.setInformativeText("\n".join(lines))
        box.setStandardButtons(QMessageBox.StandardButton.Ok)
        from glider.vision.gpu_setup import needs_cuda_torch

        driver = needs_cuda_torch()
        enable = None
        if driver is not None:
            enable = box.addButton("Enable GPU Support…", QMessageBox.ButtonRole.ActionRole)
        box.exec()
        if enable is not None and box.clickedButton() is enable:
            self._install_cuda_torch(driver)

    def offer_gpu_setup_once(self, settings: QSettings | None = None) -> bool:
        """On a machine with an NVIDIA GPU and a CPU-only torch, offer the CUDA build.

        Asked once (#221): on Windows ``uv sync`` installs PyPI's CPU-only torch,
        so a fresh install on a GPU machine tracks on the CPU without saying so.
        Returns True if the offer was shown.

        Waits, rather than stacking, while another modal (the welcome, lab
        setup) or the walkthrough is up: this is queued at launch alongside both.
        """
        from glider.first_run import is_first_run
        from glider.vision.gpu_setup import needs_cuda_torch

        s = settings if settings is not None else self._settings
        if s.value(GPU_SETUP_OFFERED_KEY, False, type=bool):
            return False
        if self._view_manager.is_runner_mode:
            return False
        if (
            QApplication.activeModalWidget() is not None
            or getattr(self, "_active_tour", None) is not None
            or is_first_run(s)
        ):
            QTimer.singleShot(2000, lambda: self.offer_gpu_setup_once(settings))
            return False
        driver = needs_cuda_torch()
        if driver is None:
            return False

        s.setValue(GPU_SETUP_OFFERED_KEY, True)
        self._ask_install_gpu(
            driver, later="You can do this later from Install GPU Support on the Tools tab."
        )
        return True

    def _on_install_gpu_support(self) -> None:
        """Install GPU support on request: the Tools card and the Tools menu.

        The launch offer is asked once; this is the way back for anyone who said
        no, or whose torch went back to the CPU build when the installer re-ran.
        It always answers, saying why there is nothing to install when there is
        not, so it is never a button that silently does nothing.
        """
        from glider.vision.gpu_setup import gpu_support

        driver, reason = gpu_support()
        if driver is None:
            QMessageBox.information(self, "Install GPU Support", reason)
            return
        self._ask_install_gpu(driver)

    def _ask_install_gpu(self, driver: tuple[int, int], later: str = "") -> None:
        answer = QMessageBox.question(
            self,
            "Enable GPU support?",
            "This computer has an NVIDIA GPU, but the PyTorch GLIDER installed "
            "runs on the CPU only, so tracking and pose models will be slow.\n\n"
            f"GLIDER can install the PyTorch build for your driver (CUDA "
            f"{driver[0]}.{driver[1]}). It is a download of about 3 GB and needs "
            "a restart afterwards." + (f"\n\n{later}" if later else ""),
        )
        if answer == QMessageBox.StandardButton.Yes:
            self._install_cuda_torch(driver)

    def _install_cuda_torch(self, driver: tuple[int, int]) -> None:
        """Install the CUDA torch build in the background, then offer a restart."""
        from PySide6.QtWidgets import QProgressDialog

        from glider.plugins.installer import InstallResult
        from glider.vision.gpu_setup import install_cuda_torch

        # The progress window is not modal, so Device Check, the Tools card and
        # the menu stay live under it. A second click would start a second pip
        # swapping the same torch at the same time.
        if getattr(self, "_gpu_install_running", False):
            QMessageBox.information(
                self, "Install GPU Support", "GPU support is already being installed."
            )
            return
        self._gpu_install_running = True

        progress = QProgressDialog("Installing GPU support…", "", 0, 0, self)
        progress.setWindowTitle("Enable GPU Support")
        # No Cancel: killing pip mid-install leaves a half-replaced torch.
        progress.setCancelButton(None)
        progress.setMinimumDuration(0)
        progress.setMinimumWidth(480)
        progress.show()

        async def _install() -> None:
            try:
                result = await install_cuda_torch(
                    driver, on_output=lambda line: progress.setLabelText(line[-120:])
                )
            except Exception as exc:  # noqa: BLE001 - report it; never strand the dialog
                # The progress window has no Cancel button, so an exception
                # left here would leave it up for good.
                logger.exception("Installing GPU support failed")
                result = InstallResult(ok=False, message=f"The install could not run: {exc}")
            # Dialogs and the restart cannot run inside this task (see
            # _on_install_extra), so they wait for the next turn of the loop.
            QTimer.singleShot(0, lambda: self._after_cuda_torch(progress, result))

        self._run_async(_install())

    def _after_cuda_torch(self, progress, result) -> None:
        self._gpu_install_running = False
        progress.close()
        if not result.ok:
            text = describe_failure(
                "Could not install GPU support",
                result.message,
                next_step="Check the internet connection, then try again. "
                "Show Details has the installer's output.",
            )
            box = QMessageBox(
                QMessageBox.Icon.Warning, "GPU support not installed", text, parent=self
            )
            if result.output:
                box.setDetailedText(result.output[-8000:])
            box.exec()
            return
        answer = QMessageBox.question(
            self,
            "Restart GLIDER?",
            f"{result.message} GLIDER needs a restart to use the GPU. Restart now?",
        )
        if answer == QMessageBox.StandardButton.Yes:
            self._restart()

    def _on_about(self) -> None:
        # Pull from the single source of truth so the About box never drifts
        # out of sync with pyproject.toml or installer metadata at release time.
        from glider import __version__

        QMessageBox.about(
            self,
            "About GLIDER",
            "GLIDER - General Laboratory Interface for Design, "
            "Experimentation, and Recording\n\n"
            f"Version {__version__}\n\n"
            "A modular experimental orchestration platform.",
        )

    # --- Undo/Redo ---

    def _on_undo(self) -> None:
        command = self._undo_stack.undo()
        if command:
            self._sync_properties_panel()
            self._show_status_message(f"Undo: {command.description()}", 2000)
            self._update_undo_redo_actions()

    def _on_redo(self) -> None:
        command = self._undo_stack.redo()
        if command:
            self._sync_properties_panel()
            self._show_status_message(f"Redo: {command.description()}", 2000)
            self._update_undo_redo_actions()

    def _sync_properties_panel(self) -> None:
        """Keep the properties form describing a node that is still there."""
        if self._node_editor is not None:
            self._node_editor.sync_properties_panel()

    def _clear_properties_panel(self) -> None:
        """Drop the properties form: its node belonged to the replaced graph."""
        if self._node_editor is not None:
            self._node_editor.clear_properties_panel()

    def _update_undo_redo_actions(self) -> None:
        if hasattr(self, "_undo_action"):
            can_undo = self._undo_stack.can_undo()
            self._undo_action.setEnabled(can_undo)
            if can_undo:
                self._undo_action.setText(f"&Undo {self._undo_stack.undo_description()}")
            else:
                self._undo_action.setText("&Undo")

        if hasattr(self, "_redo_action"):
            can_redo = self._undo_stack.can_redo()
            self._redo_action.setEnabled(can_redo)
            if can_redo:
                self._redo_action.setText(f"&Redo {self._undo_stack.redo_description()}")
            else:
                self._redo_action.setText("&Redo")

    # --- Utilities ---

    def _run_async(self, coro) -> asyncio.Task:
        """Run an async coroutine with proper task tracking.

        The done-callback both removes the task from the pending set AND
        inspects ``task.exception()`` so that exceptions raised by the
        coroutine surface in the log instead of being silently swallowed
        with the standard "Task exception was never retrieved" warning at
        GC time. Without this, emergency-stop / hardware-write / network
        failures vanish into asyncio's default handler with no operator
        visibility.
        """
        from glider.core.async_utils import log_task_exception

        task = asyncio.create_task(coro)
        self._pending_tasks.add(task)
        task.add_done_callback(self._pending_tasks.discard)
        task.add_done_callback(log_task_exception)
        return task

    def closeEvent(self, event) -> None:
        """Handle window close event.

        Cancellation is advisory in asyncio: ``task.cancel()`` only
        schedules ``CancelledError`` to be raised at the next ``await``
        point. The previous implementation immediately cleared the
        pending-task set and launched ``_core.shutdown()`` — so in-flight
        cancellations raced the shutdown sequence (a write task started
        50ms earlier could still drive a pin after the shutdown loop set
        outputs LOW). We now schedule cancellation, await drain via
        ``asyncio.gather(..., return_exceptions=True)``, and only then
        kick off ``_core.shutdown()``. A 10-second budget bounds the
        whole sequence so an unresponsive task can't block app exit.
        """
        import time

        # Ask first: a Cancel here must leave polling ("continuous read") running.
        if not self._check_save():
            event.ignore()
            return
        # Saved, or the user chose Don't Save: a clean exit leaves no recovery.
        if getattr(self, "_autosave", None) is not None:
            self._autosave.stop()
            self._autosave.discard()

        if self._device_control_panel:
            self._device_control_panel.stop_polling()

        # The Builder frame is a page of the stack, not a window, so the window
        # is what remembers its layout. Never raises; see AppShell.save_layout.
        # Not in runner mode, where the frame is off the stack and has no layout
        # worth keeping.
        if self._builder_view is not None and not self._view_manager.is_runner_mode:
            self._builder_view.save_layout(self._settings)

        # Deterministically stop the CameraPanel CV thread now that we are
        # committed to closing. Runner mode always builds a CameraPanel (nested
        # inside the DashboardView's camera stage), and its CV QThread is only stopped from
        # CameraPanel.closeEvent/destroyed — which Qt does not fire for a nested
        # child during MainWindow teardown. Calling close() here synchronously
        # joins the thread (idempotent via its isRunning() guard), so the Pi
        # kiosk-exit path can't abort with "QThread destroyed while still
        # running".
        if getattr(self, "_camera_panel", None) is not None:
            try:
                self._camera_panel.close()
            except Exception:
                logger.debug("Camera panel close failed during shutdown", exc_info=True)

        async def _drain_and_shutdown() -> None:
            pending = [t for t in self._pending_tasks if not t.done()]
            for t in pending:
                t.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            self._pending_tasks.clear()
            await self._core.shutdown()

        try:
            loop = asyncio.get_event_loop()
            if not loop.is_running():
                loop.run_until_complete(_drain_and_shutdown())
            else:
                future = asyncio.ensure_future(_drain_and_shutdown())
                deadline = time.monotonic() + 10.0
                # Bounded event-pump loop with a small sleep so we don't
                # 100%-CPU-spin (previous implementation did).
                while not future.done() and time.monotonic() < deadline:
                    QApplication.processEvents()
                    time.sleep(0.01)
                if not future.done():
                    logger.warning("Shutdown timed out after 10s; cancelling.")
                    future.cancel()
        except Exception as e:
            logger.error(f"Error during shutdown: {e}")

        event.accept()

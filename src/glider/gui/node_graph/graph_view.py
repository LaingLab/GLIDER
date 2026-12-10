"""
Node Graph View - The main canvas for visual scripting.

Uses Qt's QGraphicsView/QGraphicsScene for efficient rendering
of nodes, connections, and interactive editing.
"""

import logging
from typing import TYPE_CHECKING

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QDragEnterEvent,
    QDragMoveEvent,
    QDropEvent,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPen,
    QTransform,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QGraphicsProxyWidget,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QMenu,
    QPushButton,
    QWidget,
)

from glider.gui.styles import colors, radius, restyle

if TYPE_CHECKING:
    from glider.core.flow_engine import FlowEngine
    from glider.gui.node_graph.connection_item import ConnectionItem
    from glider.gui.node_graph.node_item import NodeItem

logger = logging.getLogger(__name__)


class NodeGraphScene(QGraphicsScene):
    """Custom scene for the node graph with grid background."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._grid_size = 20
        self._grid_color = colors.Q_BORDER
        self._grid_color_major = colors.Q_BORDER
        self._background_color = colors.Q_CANVAS

        # Set scene rect
        self.setSceneRect(-10000, -10000, 20000, 20000)
        self.setBackgroundBrush(QBrush(self._background_color))

    def drawBackground(self, painter: QPainter, rect: QRectF) -> None:
        """Draw grid background."""
        super().drawBackground(painter, rect)

        # Draw grid
        left = int(rect.left()) - (int(rect.left()) % self._grid_size)
        top = int(rect.top()) - (int(rect.top()) % self._grid_size)

        # Minor grid lines
        pen = QPen(self._grid_color, 0.5)
        painter.setPen(pen)

        lines = []
        x = left
        while x < rect.right():
            lines.append((QPointF(x, rect.top()), QPointF(x, rect.bottom())))
            x += self._grid_size

        y = top
        while y < rect.bottom():
            lines.append((QPointF(rect.left(), y), QPointF(rect.right(), y)))
            y += self._grid_size

        for line in lines:
            painter.drawLine(line[0], line[1])

        # Major grid lines (every 5th line)
        pen = QPen(self._grid_color_major, 1)
        painter.setPen(pen)

        major_size = self._grid_size * 5
        left = int(rect.left()) - (int(rect.left()) % major_size)
        top = int(rect.top()) - (int(rect.top()) % major_size)

        x = left
        while x < rect.right():
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            x += major_size

        y = top
        while y < rect.bottom():
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            y += major_size


class _GraphOverlayControls(QWidget):
    """Floating zoom/fit toolbar that sits on top of the graph viewport.

    Three small buttons — zoom-in (+), zoom-out (-), and fit-to-screen ([]) —
    rendered with the same Deep Navy palette as the rest of the chrome. The
    parent ``NodeGraphView`` is responsible for repositioning this widget on
    resize; we just emit clicks back through the buttons that the view wired
    in its constructor.

    Kept private to this module because the buttons are tightly coupled to
    NodeGraphView's zoom helpers — there's no value in exposing this as a
    reusable widget yet.
    """

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setObjectName("graphOverlayControls")
        # Transparent background so only the buttons themselves paint anything.
        # Without this, the widget rectangle paints over the grid behind it
        # and you get a visible card outline even when buttons are inactive.
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        # Don't grab focus — the graph view handles keyboard shortcuts.
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        # ``_make_button`` keeps the three buttons visually identical without
        # repeating the QSS string three times.
        self.zoom_in_btn = self._make_button("+", "Zoom in")
        self.zoom_out_btn = self._make_button("\u2212", "Zoom out")  # U+2212 minus, wider than '-'
        self.fit_btn = self._make_button("\u2922", "Fit to screen")  # U+2922 NW-SE arrow

        # Walks the flow without running it (LL-59). Wider than the others:
        # an icon alone would not say what it does.
        self.dry_run_btn = self._make_button("▶ Dry run", "")
        self.dry_run_btn.setFixedSize(92, 32)
        self.dry_run_btn.setStyleSheet(
            self.dry_run_btn.styleSheet().replace("font-size: 16px;", "font-size: 12px;")
        )
        self.dry_run_btn.setToolTip(
            "Play the flow on the canvas in real time, every Start side by side, "
            "lighting each node as it would run.\nTouches no hardware and records nothing."
        )
        # How fast a dry run plays: real time, or faster to preview a long protocol.
        self.dry_speed_btn = self._make_button("1×", "")
        self.dry_speed_btn.setFixedSize(40, 32)
        self.dry_speed_btn.setStyleSheet(
            self.dry_speed_btn.styleSheet().replace("font-size: 16px;", "font-size: 12px;")
        )
        self.dry_speed_btn.setToolTip(
            "Dry run speed: real time (1×), or 10× / 60× to preview a long protocol. "
            "Click to change, even while it runs."
        )

        layout.addWidget(self.dry_run_btn)
        layout.addWidget(self.dry_speed_btn)
        layout.addWidget(self.zoom_in_btn)
        layout.addWidget(self.zoom_out_btn)
        layout.addWidget(self.fit_btn)
        self.adjustSize()

        # The edit-lock toggle (touch mode only). It belongs to the viewport, not
        # to this widget, because it sits in the opposite corner; the view
        # positions it. It carries no inline stylesheet: touch.qss styles it by
        # object name and by the dynamic ``locked`` property.
        self.lock_btn = QPushButton(parent)
        self.lock_btn.setObjectName("graphLockButton")
        self.lock_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.set_locked_look(False)
        self.lock_btn.hide()

    def set_locked_look(self, locked: bool) -> None:
        """Make the lock button say what tapping it will do next."""
        self.lock_btn.setProperty("locked", locked)
        self.lock_btn.setText(
            "View only \u00b7 tap to edit" if locked else "Editing \u00b7 tap to lock"
        )
        restyle(self.lock_btn)
        self.lock_btn.adjustSize()

    def set_button_size(self, side: int) -> None:
        """Resize the zoom/fit buttons (32 for a mouse, 44 for a fingertip)."""
        for btn in (self.zoom_in_btn, self.zoom_out_btn, self.fit_btn):
            btn.setFixedSize(side, side)
        self.dry_run_btn.setFixedHeight(side)
        self.dry_speed_btn.setFixedHeight(side)
        self.adjustSize()

    @staticmethod
    def _make_button(label: str, tooltip: str) -> QPushButton:
        btn = QPushButton(label)
        btn.setToolTip(tooltip)
        btn.setFixedSize(32, 32)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {colors.SURFACE_1};
                color: {colors.TEXT_PRIMARY};
                border: 1px solid {colors.BORDER};
                border-radius: {radius.SMALL}px;
                font-size: 16px;
                font-weight: bold;
                padding: 0;
            }}
            QPushButton:hover {{
                background-color: {colors.SURFACE_2};
                border-color: {colors.ACCENT};
                color: {colors.ACCENT};
            }}
            QPushButton:pressed {{
                background-color: {colors.BASE};
                color: {colors.ACCENT_PRESSED};
            }}
            """)
        return btn


class NodeGraphView(QGraphicsView):
    """
    Main view for the node graph editor.

    Supports:
    - Pan and zoom navigation
    - Drag-and-drop node creation
    - Connection drawing
    - Selection and multi-selection
    - Context menus
    """

    # Signals
    node_created = Signal(str, float, float)  # node_type, x, y
    dry_run_requested = Signal()  # the overlay's Dry run button
    dry_run_speed_changed = Signal(float)  # the overlay's speed button
    node_deleted = Signal(str)  # node_id
    node_selected = Signal(str)  # node_id
    node_moved = Signal(str, float, float)  # node_id, x, y
    connection_created = Signal(
        str, int, str, int, str
    )  # from_node, from_port, to_node, to_port, conn_type
    connection_deleted = Signal(str)  # connection_id
    locked_changed = Signal(bool)  # emitted only when the lock actually flips

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)

        # Create scene
        self._scene = NodeGraphScene(self)
        self.setScene(self._scene)

        # Configure view
        self._setup_view()

        # State
        self._nodes: dict[str, NodeItem] = {}
        self._connections: dict[str, ConnectionItem] = {}
        self._flow_engine: FlowEngine | None = None

        # Interaction state
        self._panning = False
        self._pan_start = QPointF()
        self._connecting = False
        self._temp_connection = None
        self._connection_start_port = None
        self._connection_start_node = None
        self._selected_nodes: list[str] = []
        # Edit lock: when set the graph is look-and-pan only (see set_locked).
        self._locked = False
        self._touch = False

        # Zoom settings
        self._zoom = 1.0
        self._zoom_min = 0.1
        self._zoom_max = 3.0
        # The button-driven zoom uses the same step as the wheel — keeps the
        # two interaction modes feeling identical when alternated.
        self._zoom_step = 1.15

        # Floating zoom/fit controls. Positioned in resizeEvent so they stay
        # pinned to the bottom-right of the viewport regardless of size.
        self._overlay = _GraphOverlayControls(self.viewport())
        self._overlay.zoom_in_btn.clicked.connect(self.zoom_in)
        self._overlay.zoom_out_btn.clicked.connect(self.zoom_out)
        self._overlay.fit_btn.clicked.connect(self.fit_to_screen)
        self._overlay.dry_run_btn.clicked.connect(self.dry_run_requested)
        self._dry_run_speed = 1.0
        self._overlay.dry_speed_btn.clicked.connect(self.cycle_dry_run_speed)
        self._overlay.lock_btn.clicked.connect(lambda: self.set_locked(not self._locked))
        self._overlay.show()
        self._reposition_overlay()

    def _setup_view(self) -> None:
        """Configure the graphics view."""
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setDragMode(QGraphicsView.DragMode.RubberBandDrag)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        # Enable drag and drop
        self.setAcceptDrops(True)

    def set_flow_engine(self, engine: "FlowEngine") -> None:
        """Set the flow engine for node management."""
        self._flow_engine = engine

    def set_touch_mode(self, enabled: bool) -> None:
        """Switch between mouse and fingertip interaction.

        Touch mode pans on a one-finger drag over empty canvas (a mouse keeps its
        rubber band), makes the zoom buttons finger-sized and shows the edit-lock
        toggle. Desktop is the default and is left exactly as it was.
        """
        self._touch = enabled
        self.setDragMode(
            QGraphicsView.DragMode.ScrollHandDrag
            if enabled
            else QGraphicsView.DragMode.RubberBandDrag
        )
        self._overlay.set_button_size(44 if enabled else 32)
        self._overlay.lock_btn.setVisible(enabled)
        self._reposition_overlay()

    def set_locked(self, locked: bool) -> None:
        """Lock the graph to look-and-pan, or unlock it for editing.

        A locked view takes no item interaction (no node drags, selection or
        wiring), no library drops, no Delete and no context menu. Zoom, fit, Home
        and the middle-button pan stay. Emits ``locked_changed`` on a change.
        """
        if locked == self._locked:
            return
        self._locked = locked
        self.setInteractive(not locked)
        self._overlay.set_locked_look(locked)
        self.locked_changed.emit(locked)

    def is_locked(self) -> bool:
        return self._locked

    def set_lock_enabled(self, enabled: bool) -> None:
        """Enable or grey out the lock toggle (e.g. while a run is in progress)."""
        self._overlay.lock_btn.setEnabled(enabled)

    @property
    def nodes(self) -> dict[str, "NodeItem"]:
        """Get all node items."""
        return self._nodes.copy()

    @property
    def connections(self) -> dict[str, "ConnectionItem"]:
        """Get all connection items."""
        return self._connections.copy()

    def add_node(self, node_id: str, node_type: str, x: float, y: float) -> "NodeItem":
        """Add a node to the graph."""
        from glider.gui.node_graph.node_item import NodeItem

        node_item = NodeItem(node_id, node_type)
        node_item.setPos(x, y)
        self._scene.addItem(node_item)
        self._nodes[node_id] = node_item

        # Connect signals
        node_item.position_changed.connect(self._on_node_moved)
        node_item.selected_changed.connect(self._on_node_selected)

        # Connect port signals for connection creation
        self._connect_port_signals(node_item)

        logger.debug(f"Added node: {node_id} at ({x}, {y})")
        return node_item

    def _connect_port_signals(self, node_item: "NodeItem") -> None:
        """Connect port signals for connection creation."""
        for port in node_item.input_ports:
            port.connection_started.connect(
                lambda p, n=node_item: self._on_port_connection_started(n, p)
            )
            port.connection_finished.connect(
                lambda p, n=node_item: self._on_port_connection_finished(n, p)
            )
        for port in node_item.output_ports:
            port.connection_started.connect(
                lambda p, n=node_item: self._on_port_connection_started(n, p)
            )
            port.connection_finished.connect(
                lambda p, n=node_item: self._on_port_connection_finished(n, p)
            )

    def _on_port_connection_started(self, node: "NodeItem", port) -> None:
        """Handle start of connection from a port."""
        from glider.gui.node_graph.connection_item import TempConnectionItem

        self._connecting = True
        self._connection_start_port = port
        self._connection_start_node = node

        # Create temporary connection
        start_pos = port.get_scene_center()
        is_exec = port.port_type.name == "EXEC"
        self._temp_connection = TempConnectionItem(start_pos, is_exec)
        self._scene.addItem(self._temp_connection)

        logger.debug(f"Connection started from {node.node_id}:{port.name}")

    def _on_port_connection_finished(self, node: "NodeItem", port) -> None:
        """Handle end of connection at a port."""
        if not self._connecting or self._temp_connection is None:
            return

        # Remove temp connection
        self._scene.removeItem(self._temp_connection)
        self._temp_connection = None

        start_port = self._connection_start_port
        start_node = self._connection_start_node

        self._connecting = False
        if start_node is None or start_port is None:
            return
        self._emit_connection(start_node, start_port, node, port)

    def _emit_connection(self, start_node, start_port, target_node, target_port) -> bool:
        """Validate a drawn wire and emit ``connection_created`` for it.

        The one place both drag paths decide whether a wire is allowed, so
        they cannot disagree. Refused: a node to itself, output to output (or
        input to input), an exec port to a data port, and a wire that already
        exists -- drawn twice, it looks like one but the flow engine registers
        both, so its target runs twice per trigger (a pulse delivered twice).

        The ports' "connected" fill is not set here; ``add_connection`` sets it
        when the wire is really added, so a refused wire leaves none behind.
        """
        if start_node.node_id == target_node.node_id:
            logger.debug("Cannot connect node to itself")
            return False
        if start_port.is_output == target_port.is_output:
            logger.debug("Cannot connect same port types (output to output or input to input)")
            return False
        if (start_port.port_type.name == "EXEC") != (target_port.port_type.name == "EXEC"):
            logger.debug("Cannot connect an exec port to a data port")
            return False

        if start_port.is_output:
            out_node, out_port, in_node, in_port = start_node, start_port, target_node, target_port
        else:
            out_node, out_port, in_node, in_port = target_node, target_port, start_node, start_port
        from_node_id, from_port = out_node.node_id, out_port._port_index
        to_node_id, to_port = in_node.node_id, in_port._port_index
        conn_type = "exec" if out_port.port_type.name == "EXEC" else "data"

        for conn in self._connections.values():
            if (conn.from_node_id, conn.from_port, conn.to_node_id, conn.to_port) == (
                from_node_id,
                from_port,
                to_node_id,
                to_port,
            ):
                logger.debug("That connection already exists")
                return False

        self.connection_created.emit(from_node_id, from_port, to_node_id, to_port, conn_type)
        logger.debug(f"Connection created: {from_node_id}:{from_port} -> {to_node_id}:{to_port}")
        return True

    def _sync_port_fill(self, node_id: str, port_index: int, is_output: bool) -> None:
        """Draw a port as connected exactly while some wire uses it."""
        node = self._nodes.get(node_id)
        if node is None:
            return
        ports = node.output_ports if is_output else node.input_ports
        if not 0 <= port_index < len(ports):
            return
        ports[port_index].is_connected = any(
            (
                (conn.from_node_id, conn.from_port) == (node_id, port_index)
                if is_output
                else (conn.to_node_id, conn.to_port) == (node_id, port_index)
            )
            for conn in self._connections.values()
        )

    def set_node_active(self, node_id: str, active: bool, color=None) -> None:
        """Highlight the node the running flow is executing.

        *color* (a QColor) is the box it runs for in a multi-box run.
        """
        node = self._nodes.get(node_id)
        if node is not None:
            if color is None:
                node.set_active(active)
            else:
                node.set_active(active, color)

    def remove_node(self, node_id: str) -> None:
        """Remove a node from the graph."""
        if node_id in self._nodes:
            node_item = self._nodes.pop(node_id)
            self._scene.removeItem(node_item)
            # Qt sends no deselection for an item taken out of the scene, so the
            # id would stay "selected": Undo restores the node under the same id
            # and the next Delete (of a wire, say) would delete it again.
            if node_id in self._selected_nodes:
                self._selected_nodes.remove(node_id)

            # Remove associated connections
            connections_to_remove = [
                cid
                for cid, conn in self._connections.items()
                if conn.from_node_id == node_id or conn.to_node_id == node_id
            ]
            for cid in connections_to_remove:
                self.remove_connection(cid)

            logger.debug(f"Removed node: {node_id}")

    def add_connection(
        self,
        connection_id: str,
        from_node_id: str,
        from_port: int,
        to_node_id: str,
        to_port: int,
    ) -> "ConnectionItem":
        """Add a connection between nodes."""
        from glider.gui.node_graph.connection_item import ConnectionItem

        from_node = self._nodes.get(from_node_id)
        to_node = self._nodes.get(to_node_id)

        if not from_node or not to_node:
            raise ValueError("Invalid node IDs for connection")

        conn_item = ConnectionItem(
            connection_id,
            from_node,
            from_port,
            to_node,
            to_port,
        )
        self._scene.addItem(conn_item)
        self._connections[connection_id] = conn_item
        self._sync_port_fill(from_node_id, from_port, is_output=True)
        self._sync_port_fill(to_node_id, to_port, is_output=False)

        logger.debug(f"Added connection: {connection_id}")
        return conn_item

    def remove_connection(self, connection_id: str) -> None:
        """Remove a connection."""
        if connection_id in self._connections:
            conn_item = self._connections.pop(connection_id)
            self._scene.removeItem(conn_item)
            self._sync_port_fill(conn_item.from_node_id, conn_item.from_port, is_output=True)
            self._sync_port_fill(conn_item.to_node_id, conn_item.to_port, is_output=False)
            logger.debug(f"Removed connection: {connection_id}")

    def clear_graph(self) -> None:
        """Clear all nodes and connections."""
        for node_id in list(self._nodes.keys()):
            self.remove_node(node_id)
        self._nodes.clear()
        self._connections.clear()
        self._selected_nodes.clear()

    def center_on_nodes(self) -> None:
        """Center view on all nodes (legacy alias for ``fit_to_screen``)."""
        self.fit_to_screen()

    # --- Zoom controls ----------------------------------------------------
    #
    # These are the public entry points used by both the floating overlay
    # buttons and the keyboard shortcuts. ``wheelEvent`` shares ``_zoom_by``
    # so wheel and button zooms behave identically.

    def zoom_in(self) -> None:
        """Zoom in one step around the viewport center."""
        self._zoom_by(self._zoom_step, anchor_under_mouse=False)

    def zoom_out(self) -> None:
        """Zoom out one step around the viewport center."""
        self._zoom_by(1.0 / self._zoom_step, anchor_under_mouse=False)

    def fit_to_screen(self) -> None:
        """Frame all nodes inside the viewport.

        Falls back to a sensible default view (origin, 1.0 zoom) when the
        graph is empty so the button never feels broken on a fresh canvas.
        """
        if self._nodes:
            items_rect = self._scene.itemsBoundingRect()
            # Pad slightly so nodes don't touch the viewport edges; the rect
            # we hand to fitInView is interpreted in scene coordinates, so
            # 40 px of padding survives any zoom level.
            padded = items_rect.adjusted(-40, -40, 40, 40)
            if self._touch:
                self._fit_below_lock(padded)
            else:
                self.fitInView(padded, Qt.AspectRatioMode.KeepAspectRatio)
            # fitInView ignores our zoom limits (one node in a big view fits
            # at ~6x), and _zoom_by refuses any step that starts outside them,
            # so an unclamped fit left wheel and +/- dead. Clamp the result.
            fit = self.transform().m11()
            clamped = min(max(fit, self._zoom_min), self._zoom_max)
            if clamped != fit and fit > 0:
                center = padded.center()
                self.scale(clamped / fit, clamped / fit)
                self.centerOn(center)
            self._zoom = clamped
        else:
            self.resetTransform()
            self._zoom = 1.0
            self.centerOn(0, 0)

    def _fit_below_lock(self, rect: QRectF) -> None:
        """Fit ``rect`` into the part of the viewport under the lock pill.

        The pill floats over the top-left corner, so a plain fit can leave a
        node under it. This fits into the band below the pill instead.
        """
        view = QRectF(self.viewport().rect())
        free = view.adjusted(0, self._overlay.lock_btn.geometry().bottom() + 1, 0, 0)
        if free.height() < 1 or rect.isEmpty():
            self.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)
            return
        scale = min(free.width() / rect.width(), free.height() / rect.height())
        self.setTransform(QTransform.fromScale(scale, scale))
        # centerOn aims at the viewport's centre; shift by the band's offset.
        self.centerOn(rect.center() - (free.center() - view.center()) / scale)

    def _zoom_by(self, factor: float, *, anchor_under_mouse: bool) -> None:
        """Apply a zoom factor, respecting min/max bounds.

        ``anchor_under_mouse`` lets wheel-driven zooms keep whatever the
        cursor is over fixed in place, while button-driven zooms anchor to
        the viewport center (the cursor is on the button itself).
        """
        new_zoom = self._zoom * factor
        if not (self._zoom_min <= new_zoom <= self._zoom_max):
            return

        previous_anchor = self.transformationAnchor()
        self.setTransformationAnchor(
            QGraphicsView.ViewportAnchor.AnchorUnderMouse
            if anchor_under_mouse
            else QGraphicsView.ViewportAnchor.AnchorViewCenter
        )
        try:
            self.scale(factor, factor)
            self._zoom = new_zoom
        finally:
            self.setTransformationAnchor(previous_anchor)

    #: The dry run speeds the speed button steps through.
    DRY_RUN_SPEEDS = (1.0, 10.0, 60.0)

    @property
    def dry_run_speed(self) -> float:
        return self._dry_run_speed

    def cycle_dry_run_speed(self) -> None:
        """Step the dry run speed: 1x, 10x, 60x, then back to 1x."""
        speeds = self.DRY_RUN_SPEEDS
        index = speeds.index(self._dry_run_speed) if self._dry_run_speed in speeds else -1
        self._dry_run_speed = speeds[(index + 1) % len(speeds)]
        self._overlay.dry_speed_btn.setText(f"{self._dry_run_speed:g}×")
        self.dry_run_speed_changed.emit(self._dry_run_speed)

    def set_dry_running(self, running: bool) -> None:
        """Make the overlay's Dry run button say what clicking it does next."""
        btn = self._overlay.dry_run_btn
        btn.setText("■ Stop" if running else "▶ Dry run")

    def refresh_wires(self, node_id: str) -> None:
        """Redraw the wires on ``node_id`` after its ports moved in place.

        For a node whose layout changed (a subtitle appeared) rather than one
        that was dragged: unlike a move, this writes nothing to the session.
        """
        for conn in self._connections.values():
            if conn.from_node_id == node_id or conn.to_node_id == node_id:
                conn.update_path()

    def _on_node_moved(self, node_id: str, x: float, y: float) -> None:
        """Handle node position changes."""
        # Update connected wires
        for conn in self._connections.values():
            if conn.from_node_id == node_id or conn.to_node_id == node_id:
                conn.update_path()

        # Emit signal for session update
        self.node_moved.emit(node_id, x, y)

    def _on_node_selected(self, node_id: str, selected: bool) -> None:
        """Handle node selection changes."""
        if selected:
            if node_id not in self._selected_nodes:
                self._selected_nodes.append(node_id)
            self.node_selected.emit(node_id)
        else:
            if node_id in self._selected_nodes:
                self._selected_nodes.remove(node_id)

    # Event handlers
    def wheelEvent(self, event: QWheelEvent) -> None:
        """Handle zoom with mouse wheel (anchored under the cursor)."""
        factor = self._zoom_step if event.angleDelta().y() > 0 else 1.0 / self._zoom_step
        self._zoom_by(factor, anchor_under_mouse=True)

    def resizeEvent(self, event) -> None:
        """Keep the overlay controls pinned to the viewport's bottom-right corner."""
        super().resizeEvent(event)
        self._reposition_overlay()

    def _reposition_overlay(self) -> None:
        """Move the zoom/fit controls to the bottom-right and the lock to the top-left."""
        if not hasattr(self, "_overlay") or self._overlay is None:
            return
        margin = 12
        viewport = self.viewport()
        if viewport is None:
            return
        overlay_size = self._overlay.sizeHint()
        x = viewport.width() - overlay_size.width() - margin
        y = viewport.height() - overlay_size.height() - margin
        self._overlay.move(max(margin, x), max(margin, y))
        # Re-fit here too: the window's stylesheet (touch.qss: 44 px tall, its
        # own font and padding) lands after the button was first sized, and a
        # resize is the first event that comes after it.
        self._overlay.lock_btn.adjustSize()
        self._overlay.lock_btn.move(margin, margin)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        """Handle mouse press for panning and connection creation."""
        if event.button() == Qt.MouseButton.MiddleButton:
            self._panning = True
            self._pan_start = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        elif event.button() == Qt.MouseButton.LeftButton:
            # Check if clicking on a port
            scene_pos = self.mapToScene(event.position().toPoint())
            item = self._port_at(scene_pos, snap=False)

            if item is not None and not self._locked:
                # Start connection from this port
                self._start_connection_from_port(item)
                event.accept()
                return

            super().mousePressEvent(event)
        else:
            super().mousePressEvent(event)

    #: How far from a port, in screen pixels, a press or drop still counts as
    #: on it. Measured on screen so it does not shrink when zoomed out.
    PORT_SNAP_PX = 14

    def _port_at(self, scene_pos: QPointF, exclude=None, *, snap: bool = True):
        """The port under ``scene_pos``, or (with ``snap``) the nearest one nearby.

        Only drops snap: snapping a press would start a wire when someone meant
        to drag the node by its edge.

        Looks through every item at the point rather than taking ``itemAt``'s
        topmost: while a wire is being dragged its own end sits right under the
        cursor, and a drop that hit the wire instead of the port beneath it was
        a connection that silently did not happen.
        """
        from glider.gui.node_graph.port_item import PortItem

        for item in self._scene.items(scene_pos):
            if isinstance(item, PortItem) and item is not exclude:
                return item
        if not snap:
            return None

        scale = self.transform().m11() or 1.0
        reach = self.PORT_SNAP_PX / scale
        area = QRectF(scene_pos.x() - reach, scene_pos.y() - reach, 2 * reach, 2 * reach)
        best, best_d2 = None, reach * reach
        for item in self._scene.items(area):
            if not isinstance(item, PortItem) or item is exclude:
                continue
            c = item.scenePos()
            d2 = (c.x() - scene_pos.x()) ** 2 + (c.y() - scene_pos.y()) ** 2
            if d2 <= best_d2:
                best, best_d2 = item, d2
        return best

    def _start_connection_from_port(self, port) -> None:
        """Start a connection from a port."""
        from glider.gui.node_graph.connection_item import TempConnectionItem

        # Find the parent node
        parent_node = port.parentItem()
        if parent_node is None:
            return

        self._connecting = True
        self._connection_start_port = port
        self._connection_start_node = parent_node

        # Create temporary connection
        start_pos = port.get_scene_center()
        is_exec = port.port_type.name == "EXEC"
        self._temp_connection = TempConnectionItem(start_pos, is_exec)
        self._scene.addItem(self._temp_connection)

        logger.debug(f"Connection started from port: {port.name}")

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        """Handle mouse move for panning and connection drawing."""
        if self._panning:
            delta = event.position() - self._pan_start
            self._pan_start = event.position()
            self.horizontalScrollBar().setValue(int(self.horizontalScrollBar().value() - delta.x()))
            self.verticalScrollBar().setValue(int(self.verticalScrollBar().value() - delta.y()))
        elif self._connecting and self._temp_connection is not None:
            # Update temporary connection end point
            scene_pos = self.mapToScene(event.position().toPoint())
            self._temp_connection.set_end(scene_pos)
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        """Handle mouse release."""
        if event.button() == Qt.MouseButton.MiddleButton:
            self._panning = False
            self.setCursor(Qt.CursorShape.ArrowCursor)
        elif event.button() == Qt.MouseButton.LeftButton and self._connecting:
            # Check if released on a port
            scene_pos = self.mapToScene(event.position().toPoint())
            item = self._port_at(scene_pos, exclude=self._connection_start_port)

            if item is not None:
                self._finish_connection_at_port(item)
            else:
                # Cancel connection - not released on a port
                if self._temp_connection is not None:
                    self._scene.removeItem(self._temp_connection)
                    self._temp_connection = None
                self._connecting = False
                self._connection_start_port = None
                self._connection_start_node = None
        else:
            super().mouseReleaseEvent(event)

    def _finish_connection_at_port(self, target_port) -> None:
        """Finish a connection at a target port."""
        # Remove temp connection
        if self._temp_connection is not None:
            self._scene.removeItem(self._temp_connection)
            self._temp_connection = None

        start_port = self._connection_start_port
        start_node = self._connection_start_node
        target_node = target_port.parentItem()

        # Reset state
        self._connecting = False
        self._connection_start_port = None
        self._connection_start_node = None

        # Validate connection
        if start_node is None or start_port is None or target_node is None:
            return
        self._emit_connection(start_node, start_port, target_node, target_port)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        """Handle keyboard shortcuts."""
        # macOS keyboards label Backspace "delete"; leave both to an embedded
        # node widget that has focus so typing in it still works.
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) and not isinstance(
            self._scene.focusItem(), QGraphicsProxyWidget
        ):
            if self._locked:
                event.ignore()
                return
            # Delete selected connections first
            from glider.gui.node_graph.connection_item import ConnectionItem

            selected_items = self._scene.selectedItems()
            for item in selected_items:
                if isinstance(item, ConnectionItem):
                    conn_id = item.connection_id
                    self.connection_deleted.emit(conn_id)
                    self.remove_connection(conn_id)

            # Delete selected nodes
            for node_id in self._selected_nodes.copy():
                self.node_deleted.emit(node_id)
                self.remove_node(node_id)
        elif event.key() == Qt.Key.Key_Home:
            # Reset view
            self.resetTransform()
            self._zoom = 1.0
            self.centerOn(0, 0)
        elif event.key() == Qt.Key.Key_F:
            # Fit all nodes in view
            self.fit_to_screen()
        else:
            super().keyPressEvent(event)

    def contextMenuEvent(self, event) -> None:
        """Show context menu."""
        if self._locked:
            return
        menu = QMenu(self)

        # Add node submenu
        add_menu = menu.addMenu("Add Node")

        # Flow nodes
        flow_menu = add_menu.addMenu("Flow")
        flow_menu.addAction(
            "Start Experiment", lambda: self._add_node_at_cursor("StartExperiment", event.pos())
        )
        flow_menu.addAction(
            "End Experiment", lambda: self._add_node_at_cursor("EndExperiment", event.pos())
        )
        flow_menu.addAction("Delay", lambda: self._add_node_at_cursor("Delay", event.pos()))
        flow_menu.addAction("Timer", lambda: self._add_node_at_cursor("Timer", event.pos()))

        # I/O nodes
        io_menu = add_menu.addMenu("I/O")
        io_menu.addAction("Output", lambda: self._add_node_at_cursor("Output", event.pos()))
        io_menu.addAction("Input", lambda: self._add_node_at_cursor("Input", event.pos()))

        menu.addSeparator()

        # Check for selected items (nodes or connections)
        from glider.gui.node_graph.connection_item import ConnectionItem

        selected_items = self._scene.selectedItems()
        has_selected_connections = any(isinstance(item, ConnectionItem) for item in selected_items)

        if self._selected_nodes or has_selected_connections:
            menu.addAction("Delete Selected", self._delete_selected)

        menu.exec(event.globalPos())

    def _add_node_at_cursor(self, node_type: str, pos) -> None:
        """Add a node at the cursor position."""
        scene_pos = self.mapToScene(pos)
        self.node_created.emit(node_type, scene_pos.x(), scene_pos.y())

    def _delete_selected(self) -> None:
        """Delete all selected nodes and connections."""
        # Delete selected connections first
        from glider.gui.node_graph.connection_item import ConnectionItem

        selected_items = self._scene.selectedItems()
        for item in selected_items:
            if isinstance(item, ConnectionItem):
                conn_id = item.connection_id
                self.connection_deleted.emit(conn_id)
                self.remove_connection(conn_id)

        # Delete selected nodes
        for node_id in self._selected_nodes.copy():
            self.node_deleted.emit(node_id)
            self.remove_node(node_id)

    # Drag and drop handlers
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        """Handle drag enter event."""
        if self._locked:
            event.ignore()
            return
        if event.mimeData().hasText():
            text = event.mimeData().text()
            if text.startswith("node:"):
                event.acceptProposedAction()
                return
        event.ignore()

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:
        """Handle drag move event."""
        if self._locked:
            event.ignore()
            return
        if event.mimeData().hasText():
            text = event.mimeData().text()
            if text.startswith("node:"):
                event.acceptProposedAction()
                return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        """Handle drop event to create a new node."""
        if self._locked:
            event.ignore()
            return
        if event.mimeData().hasText():
            text = event.mimeData().text()
            if text.startswith("node:"):
                node_type = text[5:]  # Remove "node:" prefix
                # Convert drop position to scene coordinates
                scene_pos = self.mapToScene(event.position().toPoint())
                # Emit signal to create node
                self.node_created.emit(node_type, scene_pos.x(), scene_pos.y())
                event.acceptProposedAction()
                return
        event.ignore()

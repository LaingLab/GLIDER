"""The Builder frame: one strip, one panel each side, one content surface.

This module composes :class:`~glider.gui.shell.status_strip.StatusStrip` and
two :class:`~glider.gui.shell.side_panel.SidePanel` instances around a center
widget it is handed. **The center is a constructor argument and the shell never
inspects it** -- that is what keeps the frame testable without a node graph, a
``GliderCore`` or a ``MainWindow``, and what will let the same frame host
something else later.

Four things here are less obvious than they look:

* **A ``SidePanel`` cannot keep its own width inside a ``QSplitter``.** The
  panel's ``setFixedWidth`` wins on collapse, because a splitter honors a
  min == max child. On *expand* it does not: the splitter re-imposes the sizes
  it last handed out, so a panel the user dragged to 320 px silently comes back
  at whatever the splitter felt like. :meth:`AppShell._apply_splitter_sizes`
  exists for exactly this, and reads
  :meth:`~glider.gui.shell.side_panel.SidePanel.expanded_width` -- which
  reports the live width while expanded and the remembered one while
  collapsed -- rather than trusting the splitter.

* **The strip's toggles are wired in both directions.** Pressing one collapses
  a panel; a panel changing state moves the button back. Without the return
  path the buttons desynchronize the first time a panel collapses by any other
  route -- a rail click, or a restored layout -- and a button describing a
  state that is not on screen is worse than no button.

* **A long experiment name is a layout hazard, and the fix belongs here.** A
  ``QLabel`` reports its whole text as its minimum width, and that minimum
  propagates out through the strip to the window: an experiment named after its
  protocol can demand ~450 px under the shipped stylesheet and nearly 1 000 px
  under a default font, i.e. a window that cannot be made narrow enough for a
  laptop. Eliding in the strip was rejected because it would corrupt what
  ``name_label().text()`` reads back, so the cap is structural --
  :data:`NAME_CAP` on the label's *contribution*, with the full text intact
  underneath. The Builder's minimum width is the frame's business, not the
  strip's.

* **Geometry is stored as plain numbers, not ``saveGeometry()``.** Qt's
  ``restoreGeometry`` quietly relocates an off-screen window itself, in a way
  this module cannot inspect or predict, which makes "geometry ignored, window
  centered" (spec §10 -- a rig whose second monitor is not always plugged in)
  neither implementable nor testable. Four integers are validated before they
  are applied.

**Failure posture matches the vocabulary store**: every value read back from
:class:`QSettings` is checked, a malformed or partial one falls back to the
default and logs, and nothing here raises. A settings file must never be able
to stop the app starting.

**No color is set from Python here**, following ``side_panel.py`` and
``status_strip.py``: every part carries an ``objectName`` and ``desktop.qss``
owns the rest.
"""

from __future__ import annotations

import logging

from PySide6.QtCore import QRect, QSettings, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QFrame,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from glider.gui.shell.side_panel import (
    DEFAULT_WIDTH,
    MIN_EXPANDED_WIDTH,
    RAIL_WIDTH,
    SidePanel,
)
from glider.gui.shell.status_strip import STRIP_HEIGHT, StatusStrip

__all__ = [
    "MIN_CENTER_HEIGHT",
    "MIN_CENTER_WIDTH",
    "MIN_ON_SCREEN",
    "MIN_SHELL_HEIGHT",
    "MIN_SHELL_WIDTH",
    "NAME_CAP",
    "SETTINGS_PREFIX",
    "AppShell",
    "fit_window_to_screen",
    "primary_available_geometry",
]

logger = logging.getLogger(__name__)

#: Every key this module reads or writes lives under this ``QSettings`` group.
SETTINGS_PREFIX = "shell"

#: The narrowest the content surface may be squeezed to by two expanded panels.
#: Below this the center stops being a work surface and the panels should give
#: way instead.
MIN_CENTER_WIDTH = 240

#: The shortest a content surface is worth showing at. Not imposed on the
#: center -- the splitter is horizontal, so nothing here squeezes it
#: vertically -- but it is half of the window floor below, and it is the same
#: number the Builder gives its node graph, so the floor does not claim the
#: frame fits in less room than the thing it exists to hold.
MIN_CENTER_HEIGHT = 300

#: The smallest window the Builder is worth showing in: both panels at their
#: own minimum width either side of a usable center, and the strip above it.
#: This is a *floor under the clamping* in :func:`fit_window_to_screen`, not a
#: size anything is set to -- the splitter handles and whatever the center
#: itself demands are a few more pixels on top, and Qt takes the larger of this
#: and the layout's own minimum anyway.
MIN_SHELL_WIDTH = MIN_EXPANDED_WIDTH * 2 + MIN_CENTER_WIDTH
MIN_SHELL_HEIGHT = STRIP_HEIGHT + MIN_CENTER_HEIGHT

#: The widest an experiment name may *demand* of the window, in pixels. The
#: label still holds the whole name; this caps what it forces on everything
#: else. Roughly 40 characters at the shipped font -- long enough to read a
#: real protocol name, short enough that a laptop can still show the Builder.
NAME_CAP = 280

#: How much of a restored window has to be on a screen, in pixels each way,
#: before the saved geometry is used rather than thrown away. Enough to see and
#: to grab: a window whose only pixel on screen is one corner cannot be dragged
#: back, and every control that would fix it is past the edge.
MIN_ON_SCREEN = 120

#: Splitter indices. Named because the center is replaced by index.
_LEFT, _CENTER, _RIGHT = 0, 1, 2


class AppShell(QWidget):
    """A status strip above a ``SidePanel | center | SidePanel`` splitter.

    Args:
        center: The content surface. Any widget: the shell hosts it and never
            inspects it. ``None`` gives an empty placeholder, replaceable later
            with :meth:`set_center`.
        parent: Standard Qt parent.
        strip: A status strip owned by somebody else, to wire to instead of
            building one. ``None`` -- the default, and what every test and any
            standalone use gets -- builds and hosts its own, exactly as before.

            The window passes its own strip because the strip outgrew this
            frame: the experiment name and run state belong on every tab, not
            only the one the node graph lives on, and a strip inside this page
            disappears with the page. What stays here either way is the
            *wiring* -- the panel toggles belong to the panels, which are this
            frame's business and nobody else's.

    The shell does not populate its panels -- the owner calls
    ``shell.left.add_tab(...)``. It also does not save its own layout on close:
    it is a page of the Builder's stack, not a window, so the window that owns
    it calls :meth:`save_layout` when it closes.
    """

    def __init__(
        self,
        center: QWidget | None = None,
        parent: QWidget | None = None,
        strip: StatusStrip | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("appShell")

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Hosted here only when we built it. A strip handed in is laid out by
        # its owner; adding it to this layout would reparent it off the window
        # and back onto the page it was moved out of.
        self._hosts_strip = strip is None
        self._strip = strip if strip is not None else StatusStrip(self)
        if self._hosts_strip:
            outer.addWidget(self._strip)

        self._splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self._splitter.setObjectName("appShellSplitter")
        self._splitter.setChildrenCollapsible(False)
        outer.addWidget(self._splitter, 1)

        self._left = SidePanel(side="left", parent=self._splitter)
        self._center_host = self._build_center_host()
        self._right = SidePanel(side="right", parent=self._splitter)

        self._splitter.addWidget(self._left)
        self._splitter.addWidget(self._center_host)
        self._splitter.addWidget(self._right)
        # Panels keep the width they were given when the window resizes; the
        # center absorbs the difference. Without this the splitter scales all
        # three proportionally and a dragged panel width drifts on every
        # resize.
        self._splitter.setStretchFactor(_LEFT, 0)
        self._splitter.setStretchFactor(_CENTER, 1)
        self._splitter.setStretchFactor(_RIGHT, 0)

        self._center: QWidget | None = None
        self.set_center(center if center is not None else QWidget())

        self._cap_experiment_name()
        self._wire_toggles()

    # ----------------------------------------------------------------- build

    def _build_center_host(self) -> QFrame:
        """A fixed splitter child holding whatever the center currently is.

        The host keeps the splitter's three indices stable, so replacing the
        center never touches the splitter and never disturbs the panel sizes
        either side of it.
        """
        host = QFrame(self._splitter)
        host.setObjectName("appShellCenter")
        host.setFrameShape(QFrame.Shape.NoFrame)
        layout = QVBoxLayout(host)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self._center_layout = layout
        host.setMinimumWidth(MIN_CENTER_WIDTH)
        return host

    def _cap_experiment_name(self) -> None:
        """Stop a long experiment name widening the whole window.

        See the module docstring: the label keeps its full text, but only
        :data:`NAME_CAP` pixels of it are allowed to become a demand on the
        Builder's minimum width.
        """
        self._strip.name_label().setMaximumWidth(NAME_CAP)

    def _wire_toggles(self) -> None:
        """Connect each toggle to its panel, **and each panel back**.

        The return path is what keeps a button honest when its panel is
        collapsed by some other route.
        """
        self._strip.left_toggled.connect(self._left.toggle)
        self._strip.right_toggled.connect(self._right.toggle)
        self._left.expanded_changed.connect(self._on_left_expanded)
        self._right.expanded_changed.connect(self._on_right_expanded)
        self._strip.set_left_expanded(self._left.expanded)
        self._strip.set_right_expanded(self._right.expanded)

    # ------------------------------------------------------------- the pieces

    @property
    def strip(self) -> StatusStrip:
        """The status strip this frame's toggles drive.

        Owned by this frame, or by the window when one was handed in --
        :attr:`hosts_strip` says which. Either way the panel toggles on it are
        wired to these panels.
        """
        return self._strip

    @property
    def hosts_strip(self) -> bool:
        """Whether the strip is laid out inside this frame."""
        return self._hosts_strip

    @property
    def left(self) -> SidePanel:
        """The left panel. Populated by the owner, not by the shell."""
        return self._left

    @property
    def right(self) -> SidePanel:
        """The right panel."""
        return self._right

    @property
    def splitter(self) -> QSplitter:
        """The ``panel | center | panel`` splitter."""
        return self._splitter

    @property
    def center(self) -> QWidget:
        """The content surface currently hosted."""
        return self._center  # type: ignore[return-value]

    def set_center(self, widget: QWidget) -> None:
        """Host *widget* as the content surface, destroying the previous one.

        The shell owns what it hosts, so the outgoing widget is scheduled for
        deletion rather than left parentless -- an orphaned top-level widget
        that nothing holds is the leak this replaces. A caller that wants to
        keep the old surface must take a reference and reparent it *before*
        calling this.
        """
        previous = self._center
        if previous is widget:
            return
        if previous is not None:
            self._center_layout.removeWidget(previous)
            previous.setParent(None)
            previous.deleteLater()
        self._center = widget
        self._center_layout.addWidget(widget)

    # ----------------------------------------------------------- panel widths

    def _on_left_expanded(self, expanded: bool) -> None:
        self._strip.set_left_expanded(expanded)
        self._apply_splitter_sizes()

    def _on_right_expanded(self, expanded: bool) -> None:
        self._strip.set_right_expanded(expanded)
        self._apply_splitter_sizes()

    def _apply_splitter_sizes(self) -> None:
        """Re-impose the panels' own widths on the splitter.

        The splitter would otherwise hand an expanding panel back whatever it
        last allocated, discarding the width the user dragged. This is the one
        place that knows the panels' widths are theirs and not the splitter's.
        """
        total = self._splitter.width()
        if total <= 0:
            return  # not laid out yet; showEvent will come back to this
        available = max(total - self._splitter.handleWidth() * 2, 0)
        left = self._left.expanded_width() if self._left.expanded else RAIL_WIDTH
        right = self._right.expanded_width() if self._right.expanded else RAIL_WIDTH
        center = max(available - left - right, MIN_CENTER_WIDTH)
        self._splitter.setSizes([left, center, right])

    def showEvent(self, event) -> None:  # noqa: N802 - Qt override
        """Apply the panel widths once the splitter finally has a size.

        A layout restored before the window is shown has no splitter to act
        on; this is where it lands.
        """
        super().showEvent(event)
        self._apply_splitter_sizes()

    # ----------------------------------------------------------- persistence

    def save_layout(self, settings: QSettings) -> None:
        """Write the current layout under the ``shell/`` prefix.

        Never raises: this runs while the window is closing, and a settings
        file that cannot be written is not a reason to fail a shutdown.
        """
        try:
            window = self.window()
            rect = window.geometry()
            geometry = f"{rect.x()},{rect.y()},{rect.width()},{rect.height()}"
            values = {
                "left_expanded": self._left.expanded,
                "right_expanded": self._right.expanded,
                "left_tab": self._left.current_key(),
                "right_tab": self._right.current_key(),
                "left_width": self._left.expanded_width(),
                "right_width": self._right.expanded_width(),
                "geometry": geometry,
            }
            for key, value in values.items():
                settings.setValue(f"{SETTINGS_PREFIX}/{key}", value)
            settings.sync()
        except Exception:  # pragma: no cover - defensive, see docstring
            logger.warning("Could not save the shell layout", exc_info=True)

    def restore_layout(self, settings: QSettings) -> None:
        """Apply a previously saved layout, falling back value by value.

        Every value is checked independently, so a partial or corrupt settings
        file restores the parts it got right and defaults the rest. Nothing
        here raises.
        """
        try:
            self._restore_tabs(settings)
            self._restore_sides(settings)
            self._restore_geometry(settings)
        except Exception:  # pragma: no cover - defensive, see docstring
            logger.warning("Could not restore the shell layout; using defaults", exc_info=True)

    def _restore_tabs(self, settings: QSettings) -> None:
        for side, panel in (("left", self._left), ("right", self._right)):
            keys = panel.keys()
            if not keys:
                continue  # a panel whose tabs failed to build still has to start
            raw = settings.value(f"{SETTINGS_PREFIX}/{side}_tab")
            if raw in (None, ""):
                continue
            key = str(raw)
            # SidePanel.set_current refuses an unknown key on purpose, so the
            # fallback happens here, where the default is known.
            if key not in keys:
                logger.warning(
                    "Saved %s panel tab %r no longer exists; showing %r instead",
                    side,
                    key,
                    keys[0],
                )
                key = keys[0]
            panel.set_current(key)

    def _restore_sides(self, settings: QSettings) -> None:
        for side, panel in (("left", self._left), ("right", self._right)):
            width = _as_int(
                settings.value(f"{SETTINGS_PREFIX}/{side}_width"),
                DEFAULT_WIDTH,
                f"{side} panel width",
            )
            width = max(width, MIN_EXPANDED_WIDTH)
            expanded = _as_bool(
                settings.value(f"{SETTINGS_PREFIX}/{side}_expanded"),
                True,
                f"{side} panel state",
            )
            # Resize while expanded and *then* collapse: SidePanel records the
            # width it is at when it collapses, which is what it will come back
            # to. There is no public setter for that width, and there should
            # not be one -- it is the user's, not ours.
            if panel.expanded:
                panel.resize(width, panel.height())
            panel.set_expanded(expanded)
        self._apply_splitter_sizes()

    def _restore_geometry(self, settings: QSettings) -> None:
        raw = settings.value(f"{SETTINGS_PREFIX}/geometry")
        if raw in (None, ""):
            return
        window = self.window()
        rect = _as_rect(raw)
        if rect is None:
            logger.warning("Ignoring malformed saved window geometry %r", raw)
            self._center_window(window)
            return
        if not _on_a_screen(rect):
            # Real on a rig whose second monitor is not always plugged in.
            logger.warning(
                "Saved window geometry %s is not usably on any available screen; centering instead",
                rect,
            )
            self._center_window(window)
            return
        clamped = _clamp_to_screen(rect)
        if clamped != rect:
            # Not a rejection: the position the user left the window at is still
            # honored as far as it can be. A rectangle can parse, have area and
            # overlap a screen while still being bigger than one, and save_layout
            # writes back whatever is applied -- so a size nobody could have
            # meant would otherwise persist across every restart from here on.
            logger.warning("Saved window geometry %s does not fit; using %s", rect, clamped)
        window.setGeometry(*clamped)

    @staticmethod
    def _center_window(window: QWidget) -> None:
        """Put *window* in the middle of the primary screen, sized to fit it.

        This is the rescue path, so it may not need rescuing itself. The
        configured default size is 1400x900; centered *at its own size* on a
        1024x768 lab PC that lands at y = -66, with the title bar off the top --
        which is the same class of unreachable window this method exists to
        avoid.
        """
        available = primary_available_geometry()
        if available is None:  # pragma: no cover - a headless run with no screen
            return
        size = window.size()
        window.setGeometry(*_centered_in(available, size.width(), size.height()))


# ------------------------------------------------------------ opening a window


def primary_available_geometry() -> QRect | None:
    """The primary screen's usable area, or ``None`` if there is no screen.

    ``availableGeometry`` and not ``geometry``: the taskbar is the difference,
    and a window sized to the full screen height loses its title bar behind it
    -- which is the same unreachable window every clamp in this module exists
    to avoid.

    A function, rather than the two lines inline, so a test can substitute a
    screen. Nothing else here can be told which display to measure, and a test
    that measures the developer's own display asserts nothing.
    """
    screen = QGuiApplication.primaryScreen()
    return None if screen is None else screen.availableGeometry()


def fit_window_to_screen(
    window: QWidget,
    *,
    size: tuple[int, int],
    minimum: tuple[int, int],
    available: QRect | None = None,
) -> None:
    """Open *window* at *size*, floored at *minimum*, inside the screen.

    This is the **first launch** path. :meth:`AppShell.restore_layout` clamps a
    saved geometry carefully, but there is no saved geometry until a close has
    written one, so on a fresh machine nothing else runs: the configured size
    was applied raw, the OS centered a window wider than the display, the left
    edge landed at a negative x and the Builder's first panel tab went off the
    side of the screen.

    Both numbers are clamped, and the *minimum* is the one that matters. A
    ``setMinimumSize(1024, 768)`` on an 800 px display is a window the user
    cannot shrink to fit however the initial size is chosen -- the initial size
    alone would be a fix that lasts until the first resize. The minimum is not
    lowered past :data:`MIN_SHELL_WIDTH` x :data:`MIN_SHELL_HEIGHT` though: a
    screen smaller than the frame does not make the frame smaller, and a window
    floored below that has no room for two panels and a content surface.

    Args:
        window: The top level to size and place.
        size: ``(width, height)`` it should open at, screen permitting.
        minimum: ``(width, height)`` it should not be shrinkable below, screen
            permitting.
        available: The usable screen area, for tests. Defaults to the primary
            screen's -- which is the screen the window will appear on, since
            before it is shown there is no screen it is *on* to ask about. A
            user who later drags it to a smaller monitor is a different
            problem, and Qt handles that one.
    """
    width, height = size
    min_width, min_height = minimum
    if available is None:
        available = primary_available_geometry()
    if available is None or available.isEmpty():
        # A headless run, or a screen Qt could not measure. There is nothing to
        # clamp against, and a window is still better than no window.
        window.setMinimumSize(min_width, min_height)
        window.resize(width, height)
        return

    min_width = max(min(min_width, available.width()), min(MIN_SHELL_WIDTH, min_width))
    min_height = max(min(min_height, available.height()), min(MIN_SHELL_HEIGHT, min_height))
    window.setMinimumSize(min_width, min_height)

    x, y, width, height = _centered_in(available, max(width, min_width), max(height, min_height))
    # A floor above the screen still wins -- Qt would enforce it anyway, and a
    # window that says one size and is another is worse than an oversized one.
    # The corner stays put, so what hangs over is the far edge.
    window.setGeometry(x, y, max(width, min_width), max(height, min_height))


def _centered_in(available: QRect, width: int, height: int) -> tuple[int, int, int, int]:
    """A ``width`` x ``height`` rectangle, shrunk to fit and centered on *available*.

    Returned as four numbers for ``setGeometry`` rather than applied, because
    both callers want to say something about the result first.

    ``setGeometry`` and not ``move``: ``move`` positions the window *frame*, so
    the client rectangle lands a title bar's worth off wherever it was aimed --
    the difference between "just fits" and "hangs over the edge" for a window
    already the size of the screen.
    """
    width = min(width, available.width())
    height = min(height, available.height())
    return (
        available.x() + (available.width() - width) // 2,
        available.y() + (available.height() - height) // 2,
        width,
        height,
    )


# --------------------------------------------------------------- value parsing


def _as_bool(raw: object, default: bool, what: str) -> bool:
    """A saved flag, or *default* with a warning if it is not one.

    A missing key is not a warning -- that is simply a layout nobody has saved
    yet, which is every first launch.
    """
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int):
        return bool(raw)
    if isinstance(raw, str):
        text = raw.strip().lower()
        if text in ("true", "1", "yes", "on"):
            return True
        if text in ("false", "0", "no", "off"):
            return False
    logger.warning("Ignoring malformed saved %s %r; using %r", what, raw, default)
    return default


def _as_int(raw: object, default: int, what: str) -> int:
    """A saved number, or *default* with a warning if it is not one."""
    if raw is None:
        return default
    try:
        return int(str(raw).strip())
    except (TypeError, ValueError):
        logger.warning("Ignoring malformed saved %s %r; using %r", what, raw, default)
        return default


def _as_rect(raw: object) -> tuple[int, int, int, int] | None:
    """``"x,y,w,h"`` as four integers, or ``None`` if it is not that.

    A rectangle with no area is treated as malformed rather than obeyed: a
    zero-width window is indistinguishable from a missing one to the user.

    Magnitude is deliberately **not** judged here -- this function has no screen
    to judge it against, and "too big" is a property of the rig, not of the
    string. :func:`_clamp_to_screen` does that where the screens are known.
    """
    parts = str(raw).split(",")
    if len(parts) != 4:
        return None
    try:
        x, y, width, height = (int(part.strip()) for part in parts)
    except (TypeError, ValueError):
        return None
    if width <= 0 or height <= 0:
        return None
    return x, y, width, height


def _overlap(rect: tuple[int, int, int, int], screen) -> tuple[int, int]:
    """How much of *rect* is on *screen*, as ``(width, height)``."""
    x, y, width, height = rect
    available = screen.availableGeometry()
    across = min(x + width, available.x() + available.width()) - max(x, available.x())
    down = min(y + height, available.y() + available.height()) - max(y, available.y())
    return max(across, 0), max(down, 0)


def _on_a_screen(rect: tuple[int, int, int, int]) -> bool:
    """Whether enough of *rect* is on a screen to be worth restoring.

    Not "overlaps at all": a window at the bottom-right corner of an 800x800
    screen overlaps it by one pixel, and restoring that puts the title bar --
    and everything the user could grab to fix it -- past the edge. What has to
    be on screen is :data:`MIN_ON_SCREEN` in both directions, or the whole
    window where it is smaller than that.
    """
    for screen in QGuiApplication.screens():
        across, down = _overlap(rect, screen)
        if across >= min(MIN_ON_SCREEN, rect[2]) and down >= min(MIN_ON_SCREEN, rect[3]):
            return True
    return False


def _clamp_to_screen(rect: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """*rect*, shrunk and moved as little as possible to fit one screen.

    The screen chosen is the one *rect* already overlaps most, so a window
    restored onto a second monitor stays there rather than being dragged back
    to the primary one to be made to fit.
    """
    screens = QGuiApplication.screens()
    if not screens:  # pragma: no cover - a headless run with no screen
        return rect
    screen = max(screens, key=lambda s: _overlap(rect, s)[0] * _overlap(rect, s)[1])
    available = screen.availableGeometry()
    x, y, width, height = rect
    width = min(width, available.width())
    height = min(height, available.height())
    x = min(max(x, available.x()), available.x() + available.width() - width)
    y = min(max(y, available.y()), available.y() + available.height() - height)
    return x, y, width, height

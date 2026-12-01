"""What the one piece of chrome that cannot be summoned has to guarantee.

Every other surface in the Builder shell is on demand. This one is not, because
a board dropping 40 minutes into an unattended overnight run has to be visible
without anyone asking for it. The case these tests are written against is
mockup state 3: a device down *while recording*. If that reads as ambiguous or
easy to miss, the widget has failed however clean it looks.

**Every test here runs against a shown strip**, mirroring
``test_side_panel.py``. Qt settles geometry, visibility and style resolution on
the *show* event; a height assertion against an unshown widget measures a
sizeHint, not the thing that ships. On an earlier branch 36 dialog tests passed
against never-shown widgets, two while asserting the opposite of reality.

Three tests go further and mount the strip under the **real** ``desktop.qss``,
then read the colour Qt actually resolved. That is the only way to tell the
three failure modes apart: property set but never re-polished, re-polished but
no matching rule in the stylesheet, and a rule that fires. A widget whose
``state`` property is correct and whose colour never changed is exactly the bug
this file exists to catch.
"""

from __future__ import annotations

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QPalette
from PySide6.QtWidgets import QVBoxLayout, QWidget

from glider.gui.shell.status_strip import STRIP_HEIGHT, StatusStrip
from glider.gui.styles import load_stylesheet
from glider.gui.styles.colors import STATE_ERR, STATE_WARN

#: The mockup's rig: two healthy boards and a camera that wants a look at.
DEVICES = [("arduino", "ok"), ("harp1", "ok"), ("camera", "warn")]

#: Deliberately taller than the strip: the height assertions must prove the
#: strip refuses the space, not that nobody offered it any.
_HOST_HEIGHT = 200


def _text_colour(widget: QWidget) -> str:
    """The colour Qt resolved for *widget*'s text, after the stylesheet ran."""
    return widget.palette().color(QPalette.ColorRole.WindowText).name()


def _shown(qtbot, *, themed: bool = False, width: int = 900) -> tuple[QWidget, StatusStrip]:
    """A populated strip inside a host, shown and exposed.

    The host exists so ``themed`` can carry the application stylesheet without
    the strip itself owning one -- which is the very thing
    :func:`test_nothing_in_the_strip_sets_its_own_stylesheet` forbids, and is
    also how ``MainWindow`` applies the theme in the running app.

    Both are returned because ``qtbot.addWidget`` keeps only a weak reference:
    drop the host and Qt destroys it and, with it, the strip under test.
    """
    host = QWidget()
    qtbot.addWidget(host)
    if themed:
        # Through the app's loader, not the raw file: load_stylesheet is what
        # resolves @RADIUS_*@ and @ICONS@, and Qt discards a whole sheet it
        # cannot parse -- so reading the file directly would mount an
        # unstyled strip and fail on the colour, several steps from the cause.
        host.setStyleSheet(load_stylesheet("desktop"))

    layout = QVBoxLayout(host)
    layout.setContentsMargins(0, 0, 0, 0)
    strip = StatusStrip(parent=host)
    layout.addWidget(strip)
    layout.addStretch(1)

    strip.set_experiment("open-field-cohort-3", dirty=True)
    strip.set_run_state("idle")
    strip.set_devices(DEVICES)

    host.resize(width, _HOST_HEIGHT)
    with qtbot.waitExposed(host):
        host.show()
    qtbot.waitUntil(strip.isVisible)
    return host, strip


@pytest.fixture
def strip(qtbot):
    # Both fixtures hold the host for the whole test on purpose; see _shown.
    host, strip = _shown(qtbot)
    yield strip
    del host


@pytest.fixture
def themed_strip(qtbot):
    host, strip = _shown(qtbot, themed=True)
    yield strip
    del host


# --------------------------------------------------------------- the experiment


def test_the_experiment_name_renders(strip):
    assert strip.name_label().text() == "open-field-cohort-3"
    assert strip.name_label().isVisible()


def test_the_dirty_marker_is_tracked_but_never_shown(strip):
    """The marker is deliberately invisible: a strip that appends "- edited"
    to a name the moment you type in it is telling you what you just did.

    It is still *kept*, so anything reading it back gets the truth, and the
    window carries the real indicator -- see
    ``test_the_window_carries_the_unsaved_marker``.
    """
    strip.set_experiment("open-field-cohort-3", dirty=True)
    assert not strip.dirty_label().isVisible()
    assert strip.dirty_label().text().strip() != ""


def test_the_dirty_marker_is_kept_out_of_the_name(strip):
    """Two labels, not one string: the stylesheet greys the marker without
    greying the name, and a caller reading the name back gets the name."""
    assert strip.dirty_label().text() not in strip.name_label().text()


def test_the_name_survives_a_dirty_toggle(strip):
    """Whatever the marker does, the name is what the strip is for."""
    strip.set_experiment("open-field-cohort-3", dirty=False)
    assert strip.name_label().text() == "open-field-cohort-3"

    strip.set_experiment("open-field-cohort-3", dirty=True)
    assert strip.name_label().text() == "open-field-cohort-3"


def test_an_unnamed_experiment_still_leaves_a_readable_strip(strip):
    """A brand new session has no file yet. The strip must not go blank there."""
    strip.set_experiment("", dirty=False)

    assert strip.name_label().text().strip() != ""
    assert strip.height() == STRIP_HEIGHT


# ------------------------------------------------------------------- run state


@pytest.mark.parametrize("state", ["idle", "running", "recording", "error"])
def test_every_run_state_tags_the_pill_and_names_itself(strip, state):
    strip.set_run_state(state)

    assert strip.pill().property("state") == state
    assert strip.pill().text().strip() != ""


def test_the_four_run_states_do_not_share_a_label(strip):
    """A pill that says the same thing in two states is decoration."""
    labels = []
    for state in ("idle", "running", "recording", "error"):
        strip.set_run_state(state)
        labels.append(strip.pill().text())

    assert len(set(labels)) == 4


def test_an_unknown_run_state_is_refused_rather_than_shown_wrong(strip):
    """Run state comes from our own code, not from hardware. A pill quietly
    stuck on 'Idle' through a recording is the failure this widget exists to
    prevent, so a typo is loud."""
    with pytest.raises(ValueError):
        strip.set_run_state("paused")

    assert strip.pill().property("state") == "idle"


def test_changing_the_run_state_repolishes_so_the_new_colour_lands(themed_strip):
    """Qt resolves ``[state="..."]`` at polish time, not when the property is
    set. Without the re-polish the pill keeps the colour it opened with, and
    the property assertions above would all still pass."""
    idle = _text_colour(themed_strip.pill())

    themed_strip.set_run_state("recording")

    assert _text_colour(themed_strip.pill()) != idle
    assert _text_colour(themed_strip.pill()) == STATE_ERR


def test_the_pill_carries_a_detail_when_it_is_given_one(strip):
    """The mockup reads "Recording 04:12". The strip renders the clock; it does
    not run one -- a widget that owns a timer is a widget that keeps ticking
    after the run it was describing has stopped."""
    strip.set_run_state("recording", "04:12")

    assert strip.pill().text() == "Recording 04:12"
    assert strip.pill().property("state") == "recording"
    assert strip.run_detail() == "04:12"


def test_a_state_given_without_a_detail_drops_the_previous_one(strip):
    """Otherwise the elapsed clock of the last run survives into the next
    state, which is the same class of lie as a stale pill."""
    strip.set_run_state("recording", "04:12")

    strip.set_run_state("idle")

    assert strip.pill().text() == "Idle"
    assert strip.run_detail() == ""


# --------------------------------------------------------------------- devices


def test_one_dot_per_device_in_the_order_given(strip):
    assert strip.device_names() == ["arduino", "harp1", "camera"]
    assert len(strip.device_dots()) == len(DEVICES)
    assert all(dot.isVisible() for dot in strip.device_dots())


def test_each_dot_carries_its_state_for_the_stylesheet(strip):
    assert [dot.property("state") for dot in strip.device_dots()] == ["ok", "ok", "warn"]


def test_a_device_says_its_name_and_its_state_on_hover(strip):
    """The dot is 8 px. Anyone who has to act on a red one needs the state
    spelled out, not inferred from a colour."""
    tips = [chip.toolTip() for chip in strip.device_chips()]

    assert "harp1" in tips[1]
    assert "warn" in tips[2].lower()


def test_changing_one_device_touches_only_that_device(strip):
    """The row is updated in place rather than rebuilt, so a strip refreshed on
    a timer does not churn every widget on it -- and so 'only that dot changed'
    is a claim that can be checked at all."""
    before = strip.device_dots()

    strip.set_devices([("arduino", "ok"), ("harp1", "error"), ("camera", "warn")])

    assert strip.device_dots() == before, "same names must reuse the same widgets"
    assert [dot.property("state") for dot in strip.device_dots()] == ["ok", "error", "warn"]


def test_a_device_going_down_repolishes_its_dot(themed_strip):
    healthy = _text_colour(themed_strip.device_dots()[1])

    themed_strip.set_devices([("arduino", "ok"), ("harp1", "error"), ("camera", "warn")])

    assert _text_colour(themed_strip.device_dots()[1]) != healthy
    assert _text_colour(themed_strip.device_dots()[0]) == healthy


def test_a_different_rig_replaces_the_row(strip):
    strip.set_devices([("pi-cam", "ok")])

    assert strip.device_names() == ["pi-cam"]
    assert len(strip.device_dots()) == 1


def test_a_rig_with_no_devices_renders_rather_than_raising(strip):
    """The Builder opens before anything is connected. An empty list is the
    normal first thing this widget is told."""
    strip.set_devices([])

    assert strip.device_names() == []
    assert strip.device_dots() == []
    assert strip.height() == STRIP_HEIGHT
    assert strip.isVisible()


def test_an_unfamiliar_device_state_never_renders_as_healthy(strip):
    """Device states arrive from drivers, so the vocabulary can widen without
    this file changing. What must never happen is a state nobody recognises
    being painted the same green as a working board."""
    strip.set_devices([("harp1", "reconnecting")])

    assert strip.device_dots()[0].property("state") == "unknown"
    assert "reconnecting" in strip.device_chips()[0].toolTip()


def test_a_mapped_state_can_still_say_what_it_really_was(strip):
    """The raw text is what tells a handshake in flight from a board that has
    already dropped, and both of those paint the same amber."""
    strip.set_devices([("uno_1", "warn", "reconnecting"), ("uno_2", "warn", "connecting")])

    assert [dot.property("state") for dot in strip.device_dots()] == ["warn", "warn"]
    tips = [chip.toolTip() for chip in strip.device_chips()]
    assert "reconnecting" in tips[0]
    assert "connecting" in tips[1]
    assert "reconnecting" not in tips[1]


def test_a_detail_that_changes_reaches_the_tooltip_without_a_rebuild(strip):
    """Amber to amber is not a state change, but "connecting" to "reconnecting"
    is the whole story, so it cannot ride on the re-polish path."""
    strip.set_devices([("uno_1", "warn", "connecting")])
    before = strip.device_chips()

    strip.set_devices([("uno_1", "warn", "reconnecting")])

    assert strip.device_chips() == before, "same names must reuse the same widgets"
    assert "reconnecting" in strip.device_chips()[0].toolTip()


# ------------------------------------------------------ mockup state 3, in full


def test_a_warn_device_stands_out_from_its_neighbours(themed_strip):
    """Amber is "a board you cannot trust", and the docs tell operators to treat
    it as they would red. An 8 px dot beside a normally-coloured name does not
    do that -- the chip has to differ from the healthy devices *beside* it."""
    themed_strip.set_devices([("arduino", "ok"), ("harp1", "warn"), ("camera", "ok")])

    warn, healthy = themed_strip.device_chips()[1], themed_strip.device_chips()[0]

    assert warn.property("state") == "warn"
    assert _text_colour(warn) != _text_colour(healthy), "the name must carry the warning too"
    assert _text_colour(warn) == STATE_WARN


def test_a_device_down_mid_recording_stands_out_from_its_neighbours(themed_strip):
    """The case the whole widget is judged on.

    Being a different colour than it was a moment ago is not enough -- nobody
    was watching a moment ago. The down device has to differ from the healthy
    devices *beside it*, in the same glance, while the pill is red for a
    reason of its own.
    """
    themed_strip.set_run_state("recording")
    themed_strip.set_devices([("arduino", "ok"), ("harp1", "error"), ("camera", "ok")])

    down, healthy = themed_strip.device_chips()[1], themed_strip.device_chips()[0]

    assert themed_strip.pill().property("state") == "recording"
    assert down.property("state") == "error"
    assert _text_colour(down) != _text_colour(healthy), "the name must carry the alarm too"
    assert _text_colour(themed_strip.device_dots()[1]) != _text_colour(
        themed_strip.device_dots()[0]
    )


# --------------------------------------------------------------------- signals


def test_the_left_toggle_announces_itself_and_nothing_else(strip, qtbot):
    left: list[object] = []
    right: list[object] = []
    strip.left_toggled.connect(lambda: left.append(1))
    strip.right_toggled.connect(lambda: right.append(1))

    qtbot.mouseClick(strip.left_toggle(), Qt.MouseButton.LeftButton)

    assert len(left) == 1
    assert right == []


def test_the_right_toggle_announces_itself_and_nothing_else(strip, qtbot):
    left: list[object] = []
    right: list[object] = []
    strip.left_toggled.connect(lambda: left.append(1))
    strip.right_toggled.connect(lambda: right.append(1))

    qtbot.mouseClick(strip.right_toggle(), Qt.MouseButton.LeftButton)

    assert len(right) == 1
    assert left == []


def test_the_toggles_show_which_side_is_open(strip):
    """Mockup state 3 has the left panel open and the right one collapsed. The
    strip is told; it does not guess."""
    strip.set_left_expanded(True)
    strip.set_right_expanded(False)

    assert strip.left_toggle().isChecked() is True
    assert strip.right_toggle().isChecked() is False


def test_being_told_the_panel_state_does_not_look_like_a_click(strip):
    """The owner drives both directions. If echoing the panel's state re-emitted
    the toggle, the two would ping-pong."""
    seen: list[object] = []
    strip.left_toggled.connect(lambda: seen.append(1))

    strip.set_left_expanded(False)
    strip.set_left_expanded(True)

    assert seen == []


def test_the_palette_hint_is_a_button_and_not_a_decoration(strip, qtbot):
    """A hint nobody can press teaches the shortcut and then refuses to do the
    thing. Every user of GLIDER is a first-time user for now."""
    seen: list[object] = []
    strip.palette_requested.connect(lambda: seen.append(1))

    qtbot.mouseClick(strip.palette_hint(), Qt.MouseButton.LeftButton)

    assert len(seen) == 1


def test_the_palette_hint_names_the_shortcut(strip):
    native = QKeySequence("Ctrl+K").toString(QKeySequence.SequenceFormat.NativeText)

    assert strip.palette_hint().text() == native.replace("+", " ")
    assert native in strip.palette_hint().toolTip()


# --------------------------------------------------------------- the toggles


def _span(strip, widget: QWidget) -> tuple[int, int]:
    """*widget*'s left and right edges in the strip's own coordinates."""
    left = widget.mapTo(strip, widget.rect().topLeft()).x()
    return left, left + widget.width()


def test_each_toggle_sits_at_the_edge_of_the_panel_it_controls(strip):
    """A control belongs beside the thing it controls.

    Both toggles used to be bunched at the far left, so the button for the
    *right* panel sat as far from that panel as the strip allows -- 900 px away
    in this test, and the width of a monitor in the running app.
    """
    left = _span(strip, strip.left_toggle())
    right = _span(strip, strip.right_toggle())
    # Visible widgets only. A hidden one has no place in the row -- its span
    # collapses to the origin, which would put it "left of" the left toggle and
    # fail this for a reason that has nothing to do with where the toggles are.
    # The pill is hidden while idle, which is the state this fixture is in.
    candidates = [strip.name_label(), strip.pill(), strip.palette_hint()]
    candidates += list(strip.device_chips())
    between = [_span(strip, w) for w in candidates if w.isVisible()]

    assert between, "nothing between the toggles makes this claim vacuous"
    assert all(left[1] <= start for start, _ in between)
    assert all(right[0] >= end for _, end in between)


def test_a_toggle_carries_no_text_so_no_font_has_to_have_its_icon(strip):
    """The half-block characters this replaced are not in every font, and where
    they were they read as a rendering artefact rather than as a control. The
    icon is painted by the button itself, so it needs no glyph and takes its
    colour from the same ``desktop.qss`` rule as the button around it."""
    for toggle in (strip.left_toggle(), strip.right_toggle()):
        assert toggle.text() == ""
        assert not toggle.icon().isNull()


def test_a_toggle_names_the_side_it_controls(strip):
    """Position says it to anyone looking; this says it to anyone who is not."""
    assert "left" in strip.left_toggle().accessibleName().lower()
    assert "right" in strip.right_toggle().accessibleName().lower()
    assert "left" in strip.left_toggle().toolTip().lower()
    assert "right" in strip.right_toggle().toolTip().lower()


@pytest.mark.parametrize("side", ["left", "right"])
def test_an_open_panel_and_a_collapsed_one_do_not_draw_the_same_toggle(strip, side):
    """Read from the pixels the button actually painted, not from the property
    that was set: a state that is provably correct and looks identical is the
    whole complaint this replaces. Shapes, not glyphs, so this holds on a
    machine with no fonts."""
    toggle = getattr(strip, f"{side}_toggle")()
    tell = getattr(strip, f"set_{side}_expanded")

    tell(True)
    opened = toggle.grab().toImage()
    tell(False)
    collapsed = toggle.grab().toImage()

    assert opened != collapsed
    assert not toggle.icon().isNull()


def test_the_icon_changes_when_the_panel_is_toggled_by_a_click(strip, qtbot):
    """The click path and the told path must agree. A button whose icon only
    changed when something echoed back would show the wrong panel state for
    any strip whose signal nobody has connected yet.

    Reads the actual rendered pixels rather than an attribute that was set --
    two separately-built ``QIcon`` objects can compare unequal by identity
    while drawing the same picture, so an attribute check alone would not
    prove the click path drew anything different from the told path."""
    toggle = strip.left_toggle()
    before = toggle.icon().pixmap(toggle.iconSize()).toImage()

    qtbot.mouseClick(toggle, Qt.MouseButton.LeftButton)

    after = toggle.icon().pixmap(toggle.iconSize()).toImage()
    assert after != before


@pytest.mark.parametrize("side", ["left", "right"])
def test_being_told_the_panel_state_also_changes_the_icon(strip, side):
    """The told path must draw the new state too, not only the click path --
    :meth:`StatusStrip.set_left_expanded` sets the button with signals
    blocked, which is exactly the route ``checkStateSet`` exists to catch."""
    toggle = getattr(strip, f"{side}_toggle")()
    set_expanded = getattr(strip, f"set_{side}_expanded")

    set_expanded(True)
    opened = toggle.icon().pixmap(toggle.iconSize()).toImage()
    set_expanded(False)
    collapsed = toggle.icon().pixmap(toggle.iconSize()).toImage()

    assert opened != collapsed


def test_all_four_toggle_icons_are_visually_distinct(strip):
    """Side x open-or-collapsed is four combinations, and the icon is the only
    thing that says which one a button is in -- a bug that painted any two of
    them alike would leave a state unreadable."""
    images = {}
    for side in ("left", "right"):
        toggle = getattr(strip, f"{side}_toggle")()
        set_expanded = getattr(strip, f"set_{side}_expanded")
        for expanded in (True, False):
            set_expanded(expanded)
            images[(side, expanded)] = toggle.icon().pixmap(toggle.iconSize()).toImage()

    seen = list(images.items())
    for i, (key_a, image_a) in enumerate(seen):
        for key_b, image_b in seen[i + 1 :]:
            assert image_a != image_b, f"{key_a} and {key_b} drew the same icon"


# -------------------------------------------------------- geometry and styling


def test_the_strip_is_forty_pixels_tall_and_refuses_more(strip):
    """40 px is the budget the whole design is measured against: one strip in
    place of a menu bar and two toolbars."""
    assert STRIP_HEIGHT == 40
    assert strip.height() == STRIP_HEIGHT
    assert strip.maximumHeight() == STRIP_HEIGHT


def test_nothing_in_the_strip_sets_its_own_stylesheet(strip):
    """A widget-level stylesheet out-prioritises the application stylesheet and
    silently blocks all future theming. That trap has cost this project once."""
    offenders = [
        w.objectName() or type(w).__name__ for w in strip.findChildren(QWidget) if w.styleSheet()
    ]

    assert strip.styleSheet() == ""
    assert offenders == []

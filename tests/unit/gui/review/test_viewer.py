"""The viewer: the right video frame, the HUD over it, and the transport."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtGui import QColor  # noqa: E402

from glider.analysis.behavior.session_view import SessionView  # noqa: E402
from glider.gui.review.viewer import (  # noqa: E402
    BEHAVIOUR_CHIP_H,
    CHIP_H,
    KeypointCanvas,
    Transport,
    all_pairs,
    default_pairs,
    pair_distances,
)
from glider.gui.styles import colors  # noqa: E402


class _Reader:
    def __init__(self):
        self.asked = []

    def read_frame(self, index):
        self.asked.append(index)
        return np.zeros((48, 64, 3), dtype=np.uint8)

    def release(self):
        pass


def _view(**overrides) -> SessionView:
    xy = np.full((300, 1, 2), np.nan)
    xy[:, 0, 0] = np.arange(300)
    xy[:, 0, 1] = 100.0
    fields = {
        "labels": ["groom"] * 300,
        "frames": np.arange(300),
        "fps": 30.0,
        "xy": xy,
        "keypoint_names": ["centroid"],
        "resolution": (640, 480),
    }
    fields.update(overrides)
    return SessionView(**fields)


@pytest.fixture
def canvas(qtbot):
    widget = KeypointCanvas()
    qtbot.addWidget(widget)
    widget.resize(400, 300)
    return widget


def test_the_video_is_read_at_the_session_frame_minus_the_offset(canvas):
    canvas.set_view(_view(video_path=Path("fake.mp4"), first_video_frame=1))
    reader = _Reader()
    canvas._reader = reader
    canvas._frame_image(5)
    assert reader.asked == [4]


def test_a_frame_before_the_video_starts_reads_nothing(canvas):
    canvas.set_view(_view(video_path=Path("fake.mp4"), first_video_frame=1))
    reader = _Reader()
    canvas._reader = reader
    assert canvas._frame_image(0) is None
    assert reader.asked == []


def test_the_hud_draws_the_behaviour_chip(canvas):
    canvas.set_view(_view())
    colour = QColor(colors.LANE_MOTOR)
    canvas.set_hud(("groom  1.20 s in", colour), [])
    centre = int(12 + BEHAVIOUR_CHIP_H / 2), int(10 + BEHAVIOUR_CHIP_H / 2)
    assert canvas.grab().toImage().pixelColor(*centre) == colour
    canvas.set_show_hud(False)
    assert canvas.grab().toImage().pixelColor(*centre) != colour


def _round_arena():
    from glider.vision.arena import ArenaCalibration

    # A 400 px circle filling the middle of the 640x480 frame.
    return ArenaCalibration.from_ellipse(
        (0.5, 0.5),
        (0.5 + 200 / 640, 0.5),
        (0.5, 0.5 + 200 / 480),
        width_cm=30.0,
        frame_size=(640, 480),
    )


class TestRenderFrame:
    def test_it_is_the_video_resolution(self, canvas):
        canvas.set_view(_view())
        image = canvas.render_frame()
        assert (image.width(), image.height()) == (640, 480)

    def test_it_has_the_overlays_and_not_the_frame_caption(self, canvas):
        canvas.set_view(_view())
        canvas.set_frame(10)
        image = canvas.render_frame()
        # The pose dot at (10, 100) is in the export...
        assert image.pixelColor(10, 100) != QColor(colors.CANVAS)
        # ...and the "frame N" caption, which the widget draws at top-left, is not.
        caption = [image.pixelColor(x, 12) for x in range(8, 120)]
        assert all(c == QColor(colors.CANVAS) for c in caption)

    def test_it_does_not_disturb_the_widget(self, canvas):
        canvas.set_view(_view())
        before = canvas.grab().toImage()
        canvas.render_frame()
        assert canvas.grab().toImage() == before

    def test_without_a_session_there_is_nothing(self, canvas):
        assert canvas.render_frame() is None


def test_visited_cells_are_filled_only_inside_a_round_arena(canvas):
    canvas.set_view(_view())
    canvas.set_show_poses(False)
    canvas.set_arena(_round_arena())
    canvas.set_grid(3)
    canvas.set_visited(np.ones((3, 3), dtype=bool))
    image = canvas.render_frame()
    # The corner of the bounding box is in a visited cell but off the floor.
    assert image.pixelColor(130, 50) == QColor(colors.CANVAS)
    assert image.pixelColor(320, 240) != QColor(colors.CANVAS)


def test_the_behaviour_chip_is_larger_than_an_output_chip(canvas):
    """It is what a reviewer reads while scrubbing; the output chips are secondary."""
    assert BEHAVIOUR_CHIP_H >= 1.5 * CHIP_H
    canvas.set_view(_view())
    colour = QColor(colors.LANE_MOTOR)
    canvas.set_hud(("groom  1.20 s in", colour), [])
    image = canvas.grab().toImage()
    # A dot this far from the centre only exists on the large chip.
    centre_x, centre_y = int(12 + BEHAVIOUR_CHIP_H / 2), int(10 + BEHAVIOUR_CHIP_H / 2)
    assert image.pixelColor(centre_x + 5, centre_y) == colour


def test_hardware_chips_sit_top_right(canvas):
    canvas.set_view(_view())
    colour = QColor(colors.LANE_OUTPUT)
    canvas.set_hud(None, [("LED 470 nm", colour)])
    image = canvas.grab().toImage()
    assert any(image.pixelColor(x, 21) == colour for x in range(200, 400))


def test_poses_can_be_hidden(canvas):
    canvas.set_view(_view())
    canvas.set_trail(5.0, False)
    canvas.set_frame(100)
    scale, dx, dy = canvas._transform()
    x, y = int(100 * scale + dx), int(100 * scale + dy)
    shown = canvas.grab().toImage().pixelColor(x, y)
    canvas.set_show_poses(False)
    assert canvas.grab().toImage().pixelColor(x, y) != shown


def test_pup_outlines_are_drawn_and_can_be_hidden(canvas):
    from glider.vision.pose.pups import PupTracks

    view = _view()
    n = len(view.frames)
    box = np.array([[90, 90], [110, 90], [110, 110], [90, 110]], np.int32)
    pups = PupTracks(
        np.full((1, n, 2), 100.0), [[box] for _ in range(n)], np.zeros((1, n), bool), {}
    )
    canvas.set_view(view)
    canvas.set_trail(5.0, False)
    canvas.set_show_poses(False)
    canvas.set_frame(10)
    scale, dx, dy = canvas._transform()
    x, y = int(100 * scale + dx), int(100 * scale + dy)
    before = canvas.grab().toImage().pixelColor(x, y)
    canvas.set_retrieval(pups, None, None)
    canvas.set_show_pups(True)
    drawn = canvas.grab().toImage().pixelColor(x, y)
    assert drawn != before
    canvas.set_show_pups(False)
    assert canvas.grab().toImage().pixelColor(x, y) == before


def test_pup_numbers_read_on_a_white_arena(canvas):
    """Found by rendering over a light arena: bare near-white digits vanished into it."""
    from glider.vision.pose.pups import PupTracks

    class _White(_Reader):
        def read_frame(self, index):
            return np.full((48, 64, 3), 255, dtype=np.uint8)

    view = _view(video_path=Path("fake.mp4"))
    n = len(view.frames)
    box = np.array([[90, 90], [110, 90], [110, 110], [90, 110]], np.int32)
    pups = PupTracks(
        np.full((1, n, 2), 100.0), [[box] for _ in range(n)], np.zeros((1, n), bool), {}
    )
    canvas.set_view(view)
    canvas._reader = _White()
    canvas.set_trail(5.0, False)
    canvas.set_show_poses(False)
    canvas.set_frame(10)
    canvas.set_retrieval(pups, None, None)
    scale, dx, dy = canvas._transform()
    # The label starts 10 px right of and 8 px above the pup's centre (widget px).
    x, y = int(100 * scale + dx) + 10, int(100 * scale + dy) - 8
    image = canvas.grab().toImage()
    darkest = min(
        image.pixelColor(i, j).lightness()
        for i in range(x - 2, x + 14)
        for j in range(y - 16, y + 4)
    )
    assert darkest < 100, "the label has no dark edge, so it is invisible on a light frame"


def test_the_transport_has_every_toggle(qtbot):
    transport = Transport()
    qtbot.addWidget(transport)
    toggles = [
        transport.video_on,
        transport.poses_on,
        transport.pups_on,
        transport.trail_on,
        transport.heatmap_on,
        transport.zones_on,
        transport.hud_on,
    ]
    assert [t.text() for t in toggles] == [
        "Video",
        "Poses",
        "Pups",
        "Trail",
        "Heatmap",
        "Zones",
        "HUD",
    ]
    assert transport.heatmap_on.isChecked() is False
    assert transport.video_on.isChecked() is True
    assert "Play" in transport.play.text()


def test_overlays_toggle_like_chips(qtbot):
    """Video, Poses and Trail are chips; the rest are checkable Overlays ▾ entries."""
    from PySide6.QtWidgets import QCheckBox

    transport = Transport()
    qtbot.addWidget(transport)
    chips = [w.text() for w in transport.findChildren(QCheckBox) if not w.isHidden()]
    assert chips == ["Video", "Poses", "Trail"]
    assert "Overlays" in transport.overlays_btn.text()
    entries = [a for a in transport.overlays_menu.actions() if a.isCheckable()]
    assert [a.text() for a in entries] == [
        "Zones",
        "Arena",
        "HUD",
        "Distances",
        "Pups",
        "Objects",
        "Object distance",
        "Heatmap",
    ]
    assert entries == [
        transport.zones_on,
        transport.arena_on,
        transport.hud_on,
        transport.distances_on,
        transport.pups_on,
        transport.objects_on,
        transport.object_distance_on,
        transport.heatmap_on,
    ]
    seen = []
    transport.heatmap_on.toggled.connect(seen.append)
    transport.heatmap_on.trigger()
    assert seen == [True] and transport.heatmap_on.isChecked()


def test_transport_buttons_are_drawn_icons_not_text_glyphs(qtbot):
    transport = Transport()
    qtbot.addWidget(transport)
    steps = (transport.to_start, transport.back, transport.forward, transport.to_end)
    assert all(not button.icon().isNull() for button in steps)
    assert all(button.text() == "" for button in steps)
    assert not transport.play.icon().isNull()


def test_play_turns_into_pause_while_playing(qtbot):
    transport = Transport()
    qtbot.addWidget(transport)
    transport.set_playing(True)
    assert transport.play.text() == "Pause"
    transport.set_playing(False)
    assert transport.play.text() == "Play"


def test_the_transport_keeps_its_width_whatever_its_text(qtbot):
    """Its minimum width is the viewer panel's: text that grew it moved the video."""
    transport = Transport()
    qtbot.addWidget(transport)
    before = transport.minimumSizeHint().width()
    transport.bout.setText("grooming_bilateral_face_wash · 326.67 s · 326.33 s in")
    transport.position.setText("123,456 / 999,999")
    transport.clock.setText("-00:12:34:56")
    assert transport.minimumSizeHint().width() == before


def test_the_bout_readout_elides_but_keeps_its_text(qtbot):
    transport = Transport()
    qtbot.addWidget(transport)
    transport.bout.setText("x" * 300)
    assert transport.bout.text() == "x" * 300


def test_the_behaviour_chip_is_one_width_for_the_session(canvas):
    """A chip that tracks its text jitters every frame as the seconds tick."""
    canvas.set_hud_names(["rest", "grooming_bilateral_face_wash"])
    short = canvas.behaviour_chip_rect("rest  0.17 s in")
    long = canvas.behaviour_chip_rect("grooming_bilateral_face_wash  1.67 s in")
    assert short == long


def test_a_video_that_will_not_open_is_not_forgotten_by_the_session(canvas, monkeypatch):
    """One failed open (a share hiccup) must not strip the video from the shared view."""
    monkeypatch.setattr(
        "glider.vision.video_source.VideoFileSource.load", lambda self, _path: False
    )
    view = _view(video_path=Path("fake.mp4"))
    canvas.set_view(view)
    assert canvas._frame_image(5) is None
    assert view.video_path == Path("fake.mp4")
    assert not canvas.has_video()
    canvas.set_view(view)  # shown again: tried again
    assert canvas.has_video()


MOUSE = ["nose", "l_ear", "r_ear", "l_body", "center", "r_body", "tail_base"]


class TestKeypointPairs:
    def test_the_mouse_set_gets_its_skeleton(self):
        pairs = default_pairs(MOUSE)
        assert (0, 4) in pairs and (1, 0) in pairs and (6, 4) in pairs
        assert len(pairs) == 6

    def test_any_spelling_of_the_centre(self):
        assert default_pairs(["nose", "body_center", "tail_base"]) == [(0, 1), (2, 1)]

    def test_an_unknown_set_is_chained_in_order(self):
        assert default_pairs(["a", "b", "c"]) == [(0, 1), (1, 2)]
        assert default_pairs(["a"]) == []

    def test_all_pairs(self):
        assert all_pairs(["a", "b", "c"]) == [(0, 1), (0, 2), (1, 2)]

    def test_distances_are_in_pixels_and_nan_when_missing(self):
        points = np.array([[0.0, 0.0], [3.0, 4.0], [np.nan, np.nan]])
        got = pair_distances(points, [(0, 1), (0, 2), (0, 9)])
        assert got[0] == pytest.approx(5.0)
        assert np.isnan(got[1]) and np.isnan(got[2])


class TestDistanceOverlay:
    def _mouse_view(self):
        xy = np.zeros((10, 7, 2))
        xy[:, :, 0] = np.arange(7) * 20 + 100
        xy[:, :, 1] = 200.0
        return _view(labels=["groom"] * 10, frames=np.arange(10), xy=xy, keypoint_names=MOUSE)

    def test_pairs_default_until_chosen(self, canvas):
        canvas.set_view(self._mouse_view())
        assert canvas.pairs() == default_pairs(MOUSE)
        canvas.set_pairs([(0, 6), (0, 99)])  # an index past the set is dropped
        assert canvas.pairs() == [(0, 6)]
        canvas.set_pairs(None)
        assert canvas.pairs() == default_pairs(MOUSE)

    def test_pairs_belong_to_their_keypoint_set(self, canvas):
        canvas.set_view(self._mouse_view())
        canvas.set_pairs([(0, 6)])
        canvas.set_view(_view())  # one keypoint: nothing to measure
        assert canvas.pairs() == []
        canvas.set_view(self._mouse_view())
        assert canvas.pairs() == [(0, 6)]

    def test_drawing_distances_paints_without_error(self, canvas):
        canvas.set_view(self._mouse_view())
        canvas.set_show_distances(True)
        canvas.grab()  # runs paintEvent

    def test_the_transport_has_the_toggle_off(self, qtbot):
        transport = Transport()
        qtbot.addWidget(transport)
        assert transport.distances_on.text() == "Distances"
        assert not transport.distances_on.isChecked()


def _grid_view():
    from glider.analysis.behavior.session_view import ObjectTrack

    xy = np.full((300, 2), np.nan)
    xy[:, 0], xy[:, 1] = 400.0, 300.0
    boxes = np.tile([300.0, 250.0, 500.0, 350.0], (300, 1))
    grid = ObjectTrack(name="grid", path=Path("vDLC_grid.csv"), xy=xy, boxes=boxes)
    return _view(objects=[grid])


def test_an_object_is_drawn_as_its_box(canvas):
    canvas.set_view(_grid_view())
    canvas.set_show_poses(False)
    canvas.set_trail(5.0, False)
    image = canvas.render_frame()
    colour = QColor(colors.OBJECTS[0])
    # The box's left edge, somewhere down its dashed line.
    edge = [image.pixelColor(300, y) for y in range(255, 345)]
    assert colour in edge
    # Outlined, not filled: inside the box (clear of the dot) is the canvas.
    assert image.pixelColor(340, 330) == QColor(colors.CANVAS)
    canvas.set_show_objects(False)
    image = canvas.render_frame()
    assert colour not in [image.pixelColor(300, y) for y in range(255, 345)]


def test_the_objects_toggle_is_in_the_overlays_menu(qtbot):
    transport = Transport()
    qtbot.addWidget(transport)
    assert transport.objects_on in transport.overlays_menu.actions()
    assert transport.objects_on.isChecked()


def test_object_distance_is_measured_to_the_edge_or_the_centre(canvas):
    view = _grid_view()  # a still box 300..500 x 250..350, centre (400, 300)
    body = np.tile([250.0, 300.0], (300, 1))
    body[5] = (450.0, 300.0)  # on the grid
    canvas.set_view(view)
    canvas.set_object_distance(body, "edge")
    ((name, start, end, px),) = canvas.object_distance_at(0)
    assert name == "grid" and end.tolist() == [300.0, 300.0] and px == 50.0
    assert canvas.object_distance_at(5)[0][3] == 0.0
    canvas.set_object_distance(body, "centre")
    assert canvas.object_distance_at(0)[0][3] == 150.0
    canvas.set_object_distance(None)
    assert canvas.object_distance_at(0) == []


def test_the_distance_line_is_drawn(canvas):
    canvas.set_view(_grid_view())
    canvas.set_show_poses(False)
    canvas.set_trail(5.0, False)
    canvas.set_show_objects(False)
    canvas.set_object_distance(np.tile([100.0, 300.0], (300, 1)), "edge")
    background = QColor(colors.CANVAS)

    def line():
        # Along the dotted line from (100, 300) to the box's edge at (300, 300),
        # clear of the label above it.
        image = canvas.render_frame()
        return sum(image.pixelColor(x, 300) != background for x in range(110, 290))

    assert line() > 30
    canvas.set_show_object_distance(False)
    assert line() == 0

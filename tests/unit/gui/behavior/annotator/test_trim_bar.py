"""Tests for the per-clip trim editor (timeline) widget.

The pure geometry/clamping helpers are tested without a Qt event loop;
the widget-level behavior uses the shared QApplication pattern.
"""

from __future__ import annotations

import pytest

# ---------------------------------------------------------------------------
# Pure helpers — no Qt required
# ---------------------------------------------------------------------------


def test_compute_window_pads_both_sides():
    from glider.gui.behavior.annotator.trim_bar import compute_window

    assert compute_window(480, 500, pad=30) == (450, 530)


def test_compute_window_clamps_low_to_zero():
    from glider.gui.behavior.annotator.trim_bar import compute_window

    assert compute_window(10, 30, pad=30) == (0, 60)


def test_compute_window_clamps_high_to_n_frames_when_known():
    from glider.gui.behavior.annotator.trim_bar import compute_window

    assert compute_window(480, 500, pad=30, n_frames=510) == (450, 510)


def test_compute_window_unknown_n_frames_leaves_high_unclamped():
    from glider.gui.behavior.annotator.trim_bar import compute_window

    assert compute_window(480, 500, pad=30, n_frames=None) == (450, 530)


def test_clamp_trim_bounds_within_window_unchanged():
    from glider.gui.behavior.annotator.trim_bar import clamp_trim_bounds

    assert clamp_trim_bounds(472, 508, 450, 530) == (472, 508)


def test_clamp_trim_bounds_clips_to_window_edges():
    from glider.gui.behavior.annotator.trim_bar import clamp_trim_bounds

    assert clamp_trim_bounds(440, 460, 450, 530) == (450, 460)
    assert clamp_trim_bounds(500, 560, 450, 530) == (500, 530)


def test_clamp_trim_bounds_enforces_in_before_out():
    from glider.gui.behavior.annotator.trim_bar import clamp_trim_bounds

    in_f, out_f = clamp_trim_bounds(508, 472, 450, 530)
    assert in_f < out_f
    assert out_f - in_f >= 1


# ---------------------------------------------------------------------------
# TrimBar widget — needs a QApplication
# ---------------------------------------------------------------------------


_APP = None  # module-global so the QApplication wrapper isn't GC'd mid-test


def _app():
    global _APP
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:
        pytest.skip("PySide6 required")
    _APP = QApplication.instance() or QApplication([])
    return _APP


def _make_bar():
    _app()
    from glider.gui.behavior.annotator.trim_bar import TrimBar

    bar = TrimBar()
    bar.set_window(450, 530)
    bar.set_bounds(472, 508)
    return bar


def test_trimbar_reports_bounds():
    bar = _make_bar()
    assert bar.bounds() == (472, 508)


def test_trimbar_set_bounds_clamps_to_window():
    bar = _make_bar()
    bar.set_bounds(400, 999)  # both outside the [450, 530] window
    assert bar.bounds() == (450, 530)


def test_trimbar_nudge_handles():
    bar = _make_bar()
    bar.nudge_in(+3)
    bar.nudge_out(-4)
    assert bar.bounds() == (475, 504)


def test_trimbar_nudge_in_cannot_cross_out():
    bar = _make_bar()
    bar.set_bounds(500, 502)
    bar.nudge_in(+50)  # would shoot past out
    in_f, out_f = bar.bounds()
    assert in_f < out_f


def test_trimbar_emits_bounds_changed():
    bar = _make_bar()
    seen = []
    bar.bounds_changed.connect(lambda i, o: seen.append((i, o)))
    bar.nudge_out(-2)
    assert seen and seen[-1] == bar.bounds()


# ---------------------------------------------------------------------------
# Mouse: grabbing a handle is not an edit (LL-99)
# ---------------------------------------------------------------------------


def _press(bar, x):
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent

    pos = QPointF(x, bar.height() / 2)
    event = QMouseEvent(
        QMouseEvent.Type.MouseButtonPress,
        pos,
        pos,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    bar.mousePressEvent(event)
    bar.mouseReleaseEvent(event)


def test_pressing_on_a_handle_does_not_move_it():
    """Below one pixel per frame, pixel -> frame does not round-trip, so a
    plain click on a handle used to shift it a frame -- an 'edit' the
    annotator then saved over the zone on the next navigation."""
    _app()
    from glider.gui.behavior.annotator.trim_bar import TrimBar

    bar = TrimBar()
    bar.resize(420, 44)
    bar.set_window(0, 1000)  # ~2.5 frames per pixel
    seen = []

    def record(in_f, out_f):
        seen.append((in_f, out_f))

    for frame in range(100, 140):
        bar.set_bounds(frame, 900)
        bar.bounds_changed.connect(record)
        _press(bar, bar._frame_to_x(frame))
        bar.bounds_changed.disconnect()
        assert bar.bounds() == (frame, 900)
        assert seen == []


def test_pressing_right_of_coincident_handles_grabs_out():
    """A one-frame span on a long window draws both handles on one pixel.
    Clicking right of them used to grab IN and shove OUT along with it."""
    _app()
    from glider.gui.behavior.annotator.trim_bar import TrimBar

    bar = TrimBar()
    bar.resize(420, 44)
    bar.set_window(0, 1000)
    bar.set_bounds(500, 501)
    _press(bar, bar._frame_to_x(500) + 40)
    in_f, out_f = bar.bounds()
    assert in_f == 500
    assert out_f > 501


def test_pressing_away_from_the_handles_still_jumps_the_nearer_one():
    bar = _make_bar()
    bar.resize(420, 44)
    _press(bar, bar._frame_to_x(460))
    assert bar.bounds() == (460, 508)

"""Browsing clips must never change a saved zone the user did not edit (LL-82).

A saved zone can be longer than the clip's padded trim window -- a long groom
that a short proposed clip only overlaps. Loading that clip used to clamp the
zone to the window, and the next navigation wrote the clamped span back:
``groom 50-400`` became ``70-160`` with no key pressed.
"""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from glider.analysis.behavior.annotations import (  # noqa: E402
    AnnotationStore,
    BehaviorZone,
)
from glider.gui.behavior.annotator.main_window import AnnotatorWindow  # noqa: E402
from glider.gui.behavior.annotator.sampler import ProposedClip  # noqa: E402


def _window(tmp_path, qtbot):
    ann = tmp_path / "a_annotations.csv"
    store = AnnotationStore()
    # Far longer than clip 0's padded window (100-130 padded by 1 s @ 30 fps
    # gives 70-160).
    store.add(BehaviorZone(behavior="groom", start_frame=50, end_frame=400))
    store.save_csv(ann)
    video = tmp_path / "a.mp4"
    clips = [
        ProposedClip(0, 115, 100, 130, 1.0, str(video)),
        ProposedClip(1, 915, 900, 930, 1.0, str(video)),
    ]
    w = AnnotatorWindow(clips=clips, videos_meta={video: ann}, fps=30.0)
    qtbot.addWidget(w)
    return w, ann


def _zones(ann):
    return [(z.behavior, z.start_frame, z.end_frame) for z in AnnotationStore.load_csv(ann)]


def test_navigating_away_keeps_a_zone_longer_than_the_window(tmp_path, qtbot):
    w, ann = _window(tmp_path, qtbot)
    w._go_to(1)  # the clip bound to the groom zone
    assert w._clip_zone[0].end_frame == 400
    w._go(+1)
    w._go(-1)
    w.close()
    assert _zones(ann) == [("groom", 50, 400)]


def test_the_trim_bar_shows_the_whole_saved_zone(tmp_path, qtbot):
    """Widen the window to the zone, so what is shown is what is saved."""
    w, _ = _window(tmp_path, qtbot)
    w._go_to(1)
    assert w.trim_bar.bounds() == (50, 400)


def test_an_edit_to_a_long_zone_is_still_saved(tmp_path, qtbot):
    w, ann = _window(tmp_path, qtbot)
    w._go_to(1)
    w.trim_bar.nudge_out(-1)
    w._go(+1)
    assert _zones(ann) == [("groom", 50, 399)]

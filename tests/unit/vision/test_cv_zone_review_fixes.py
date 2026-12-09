"""Live tracking review fixes (LL-111): zone exit, zone edits, tracker state, shared objects."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np

from glider.vision.cv_processor import (
    CVProcessor,
    CVSettings,
    Detection,
    DetectionBackend,
    ObjectTracker,
)
from glider.vision.zones import Zone, ZoneConfiguration, ZoneShape, ZoneTracker


def _det(x: int) -> Detection:
    return Detection(class_id=0, class_name="mouse", confidence=0.9, bbox=(x, 10, 10, 10))


def _frame() -> np.ndarray:
    return np.zeros((48, 64, 3), dtype=np.uint8)


def _zone(zone_id: str = "left") -> Zone:
    return Zone(
        id=zone_id,
        name=zone_id,
        shape=ZoneShape.RECTANGLE,
        vertices=[(0.0, 0.0), (0.5, 1.0)],
        color=(255, 0, 0),
    )


def _processor(frames: list[list[Detection]]) -> CVProcessor:
    proc = CVProcessor(
        CVSettings(backend=DetectionBackend.BACKGROUND_SUBTRACTION, max_disappeared=1)
    )
    assert proc.initialize()
    proc._detect = MagicMock(spec=proc._detect, side_effect=frames)
    config = ZoneConfiguration()
    config.add_zone(_zone())
    proc.set_zone_configuration(config)
    return proc


def test_a_zone_empties_when_the_last_animal_is_lost():
    proc = _processor([[_det(5)]] * 3 + [[]] * 20)
    exits = []
    proc.on_zone_update(lambda states: exits.append(states["left"].exited))
    for i in range(23):
        proc.process_frame(_frame(), float(i))

    state = proc.get_zone_states()["left"]
    assert not state.occupied
    assert any(exits)  # On Exit had something to fire on


def test_a_zone_added_to_the_shared_configuration_mid_frame_does_not_drop_the_frame():
    # The zone editor appends to the live configuration in place before it
    # calls set_zone_configuration.
    config = ZoneConfiguration()
    config.add_zone(_zone("left"))
    tracker = ZoneTracker()
    tracker.set_zone_configuration(config)
    config.add_zone(_zone("right"))

    obj = ObjectTracker().update([_det(5)])
    states = tracker.update(obj, 64, 48)

    assert states["right"].occupied


def test_tracked_objects_handed_out_are_not_the_trackers_own():
    tracker = ObjectTracker()
    (first,) = tracker.update([_det(5)])
    tracker.update([_det(30)])
    assert first.bbox == (5, 10, 10, 10)  # frame N's row keeps frame N's box


def test_a_run_start_reset_keeps_the_named_animals():
    proc = CVProcessor(CVSettings())
    identity = MagicMock()
    proc._identity = identity
    proc._tracker = ObjectTracker()
    proc._tracker.update([_det(5)])

    proc.reset(keep_identity=True)

    assert proc._identity is identity
    assert proc._tracker._next_id == 0
    proc.reset()
    assert proc._identity is None

"""GliderCore wiring from the recording/tracking review (LL-95, LL-111)."""

from __future__ import annotations

from glider.core.glider_core import GliderCore
from glider.vision.video_recorder import RecordingState


def test_writer_failures_reach_the_error_callbacks():
    core = GliderCore()
    seen = []
    core.on_error(lambda source, error: seen.append(source))
    core._video_recorder._on_writer_error(OSError("disk full"))
    core._tracking_logger._writer_error_callback(OSError("share dropped"))
    assert seen == ["video", "tracking"]


def test_tracking_frames_follow_the_recording_video():
    core = GliderCore()
    assert core._video_frame_index_source() is None
    core._video_recorder._state = RecordingState.RECORDING
    assert core._video_frame_index_source() == core._video_recorder.frame_index_of


async def test_stop_closes_a_tracking_log_that_failed(tmp_path):
    core = GliderCore()
    tracking = core._tracking_logger
    tracking.set_output_directory(tmp_path)
    await tracking.start("t")
    tracking._failed = True
    tracking._recording = False  # what the fifth write error leaves behind

    await core._stop_recorders()

    assert not tracking.in_session

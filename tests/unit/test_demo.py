"""The no-hardware demo (LL-47): its clip, its experiment, and a whole run.

The demo is only worth having if it works on a machine with nothing plugged in
and no model downloaded, so these run it the way the app does -- a real
GliderCore, the mock board, background subtraction, the Zone Input node --
and check the LED really was switched as the animal came and went.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path

import pytest

from glider import demo
from glider.core.hardware_manager import HardwareManager
from glider.hal.mock_board import MockBoard

ROOT = Path(__file__).resolve().parents[2]


def _load_generator():
    spec = importlib.util.spec_from_file_location(
        "make_demo_video", ROOT / "tools" / "make_demo_video.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ------------------------------------------------------------------ the clip


def test_the_clip_ships_in_the_package_and_is_small():
    video = demo.demo_video_path()
    assert video.is_file(), "the demo clip is missing from glider/assets"
    assert video.stat().st_size < 2 * 1024 * 1024


def test_package_data_includes_the_clip():
    """Without the pattern a wheel installs the demo with nothing to play."""
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"assets/*.mp4"' in text


def test_the_clip_is_640x480_at_30fps_for_20s():
    from glider.vision.video_source import VideoFileSource

    source = VideoFileSource()
    assert source.load(demo.demo_video_path())
    try:
        assert source.resolution == (640, 480)
        assert source.fps == pytest.approx(30.0)
        assert source.frame_count == 600
    finally:
        source.release()


def test_the_generated_path_visits_the_zone_several_times():
    """The script steers the animal through ZONE_RECT; if either moves alone
    the demo plays a run in which nothing ever happens."""
    gen = _load_generator()
    (x1, y1), (x2, y2) = demo.ZONE_RECT
    inside = [
        x1 * gen.WIDTH <= x <= x2 * gen.WIDTH and y1 * gen.HEIGHT <= y <= y2 * gen.HEIGHT
        for x, y in gen.path()
    ]
    entries = sum(1 for prev, now in zip(inside, inside[1:], strict=False) if now and not prev)
    assert entries >= 3
    assert not inside[0], "the animal should start outside the zone"


def test_the_generator_is_deterministic():
    gen = _load_generator()
    assert (gen.path() == gen.path()).all()


def test_the_generator_writes_a_playable_clip(tmp_path):
    from glider.vision.video_source import VideoFileSource

    gen = _load_generator()
    out = gen.render(tmp_path / "clip.mp4")
    source = VideoFileSource()
    assert source.load(out)
    source.release()


# ------------------------------------------------------------ the experiment


def test_the_mock_board_is_a_registered_driver():
    """The demo file names driver "mock"; it has to open in a fresh process."""
    assert HardwareManager.get_driver_class("mock") is MockBoard


def test_the_demo_experiment_reads_back(tmp_path):
    from glider.core.glider_core import GliderCore

    path = demo.write_demo_experiment(tmp_path, recording_directory=tmp_path / "runs")
    session = GliderCore().read_session_file(path)

    assert session.metadata.name == demo.DEMO_EXPERIMENT_NAME
    assert session.metadata.recording_directory == str(tmp_path / "runs")
    assert [b.driver_type for b in session.hardware.boards] == ["mock"]
    assert [z["id"] for z in session.zones.zones] == [demo.ZONE_ID]
    types = sorted(n.node_type for n in session.flow.nodes)
    assert types == ["Output", "Output", "ZoneInput"]


def test_the_demo_tracks_with_background_subtraction():
    """No GPU and no model download: the whole point of the demo."""
    from glider.vision.cv_processor import CVSettings, DetectionBackend

    settings = CVSettings.from_dict(demo.demo_session_dict()["vision"])
    assert settings.backend is DetectionBackend.BACKGROUND_SUBTRACTION


def test_writing_the_demo_again_restores_it(tmp_path):
    path = demo.write_demo_experiment(tmp_path)
    path.write_text("{}", encoding="utf-8")
    demo.write_demo_experiment(tmp_path)
    assert json.loads(path.read_text(encoding="utf-8"))["metadata"]["name"] == "GLIDER demo"


# ------------------------------------------------------------ the run folder


def test_adopt_names_the_clip_after_the_recording(tmp_path):
    (tmp_path / "GLIDER_demo_20261201_120000_tracking.csv").write_text("x", encoding="utf-8")
    copied = demo.adopt_demo_video(tmp_path)
    assert copied == tmp_path / "GLIDER_demo_20261201_120000.mp4"
    assert copied.stat().st_size == demo.demo_video_path().stat().st_size


def test_adopt_without_tracking_copies_nothing(tmp_path):
    assert demo.adopt_demo_video(tmp_path) is None
    assert not list(tmp_path.iterdir())


# --------------------------------------------------------------- a whole run


async def test_the_demo_runs_end_to_end_on_simulated_devices(tmp_path):
    """Load the demo, feed it the clip in place of a camera, and the LED fires.

    Frames go through the core's own CV processor and tracking logger, as the
    camera panel hands them over during a rehearsal; zone updates reach the
    Zone Input node over the live signal bus, and the Output nodes drive the
    mock board.
    """
    from glider.analysis.cohort import is_recording
    from glider.core.experiment_session import SessionState
    from glider.core.glider_core import GliderCore
    from glider.vision.video_source import VideoFileSource
    from glider.vision.zones import ZoneConfiguration

    path = demo.write_demo_experiment(tmp_path, recording_directory=tmp_path / "runs")
    core = GliderCore()
    await core.initialize(load_plugins=False)
    try:
        await core.load_experiment(path)
        zones = ZoneConfiguration.from_dict(core.session.zones.to_dict())
        core.cv_processor.set_zone_configuration(zones)
        core.tracking_logger.set_zone_configuration(zones)
        run = tmp_path / "runs" / "run01"
        run.mkdir(parents=True)
        core.set_recording_directory(run)
        core.video_recording_enabled = False

        board = core.hardware_manager.get_board(demo.BOARD_ID)
        assert isinstance(board, MockBoard)
        led_values: list[bool] = []
        original = board.write_digital

        async def _spy(pin, value):
            if pin == demo.LED_PIN:
                led_values.append(bool(value))
            await original(pin, value)

        board.write_digital = _spy

        core.rehearsal_feed = True
        try:
            await core.start_experiment()
        finally:
            core.rehearsal_feed = False
        assert core.state is SessionState.RUNNING
        assert core.tracking_logger.in_session, "a rehearsal with no camera must still track"
        for _ in range(5):
            await asyncio.sleep(0)  # let the Zone Input node subscribe

        core.cv_processor.initialize()
        source = VideoFileSource()
        assert source.load(demo.demo_video_path())
        try:
            for n, frame in source.frames():
                ts = 1_000_000.0 + n / source.fps
                _dets, tracked, motion = core.cv_processor.process_frame(frame, ts)
                core.tracking_logger.log_frame(
                    ts, tracked, motion.motion_detected, motion.motion_area
                )
                await asyncio.sleep(0)
        finally:
            source.release()
        for _ in range(20):
            await asyncio.sleep(0.01)
        await core.stop_experiment()
    finally:
        await core.shutdown()

    on = [v for v in led_values if v]
    assert len(on) >= 3, f"the LED should turn on at each zone entry, got {led_values}"
    assert False in led_values, "leaving the zone should turn the LED off"
    assert list(run.glob("*_tracking.csv")), "no tracking CSV was written"
    assert is_recording(run), "Session Review would not see this folder as a recording"
    assert demo.adopt_demo_video(run) is not None

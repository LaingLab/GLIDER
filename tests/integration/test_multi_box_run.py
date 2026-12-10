"""A multi-box experiment, end to end through GliderCore.

Two boxes in one flow survive save and reopen, run together, finish one at a
time, and leave per-box start/end markers in the run's event log.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from glider.core.experiment_session import SessionState
from glider.core.glider_core import GliderCore


def _add_box(core: GliderCore, box: str, duration: float) -> None:
    engine = core.flow_engine
    engine.create_node(node_id=f"{box}-start", node_type="StartExperiment", state={"box": box})
    engine.create_node(node_id=f"{box}-delay", node_type="Delay", state={"duration": duration})
    engine.create_node(node_id=f"{box}-end", node_type="EndExperiment")
    engine.create_connection(f"{box}-c0", f"{box}-start", 0, f"{box}-delay", 0, "exec")
    engine.create_connection(f"{box}-c1", f"{box}-delay", 0, f"{box}-end", 0, "exec")


@pytest.mark.asyncio
async def test_two_boxes_run_together_and_finish_separately(tmp_path: Path):
    experiment_path = tmp_path / "two-boxes.glider"
    recordings_dir = tmp_path / "recordings"

    authoring = GliderCore()
    await authoring.initialize()
    try:
        authoring.session.name = "Two Boxes"
        _add_box(authoring, "Box 1", 0.1)
        _add_box(authoring, "Box 2", 0.6)
        await authoring.save_experiment(experiment_path)
    finally:
        await authoring.shutdown()

    core = GliderCore()
    await core.initialize()
    core.set_recording_directory(recordings_dir)
    core.video_recording_enabled = False
    core.cv_processing_enabled = False
    finished: list[str] = []
    try:
        await core.load_experiment(experiment_path)
        assert core.flow_engine.box_names() == ["Box 1", "Box 2"]
        core.flow_engine.on_box_complete(finished.append)

        await core.start_experiment()
        assert core.state is SessionState.RUNNING

        # Box 1 finishes first, and the run keeps going for Box 2.
        for _ in range(100):
            if finished:
                break
            await asyncio.sleep(0.02)
        assert finished == ["Box 1"]
        assert core.state is SessionState.RUNNING

        for _ in range(200):
            if core.state is SessionState.READY:
                break
            await asyncio.sleep(0.02)
        assert finished == ["Box 1", "Box 2"]
        assert core.state is SessionState.READY
    finally:
        await core.shutdown()

    (events,) = recordings_dir.glob("*_events.csv")
    rows = [line.split(",") for line in events.read_text(encoding="utf-8").splitlines()]
    logged = [row[-1] for row in rows if len(row) > 3 and row[3] == "flow_marker"]
    # Every box's start and end, in the order they happened.
    assert logged == ["start", "start:Box 1", "start:Box 2", "end:Box 1", "end:Box 2", "end"]


@pytest.mark.asyncio
async def test_an_unnamed_start_among_boxes_refuses_to_start(tmp_path: Path):
    experiment_path = tmp_path / "mixed.glider"
    authoring = GliderCore()
    await authoring.initialize()
    try:
        _add_box(authoring, "Box 1", 0.1)
        engine = authoring.flow_engine
        engine.create_node(node_id="loose", node_type="StartExperiment")
        engine.create_node(node_id="loose-end", node_type="EndExperiment")
        engine.create_connection("lc", "loose", 0, "loose-end", 0, "exec")
        await authoring.save_experiment(experiment_path)
    finally:
        await authoring.shutdown()

    core = GliderCore()
    await core.initialize()
    core.set_recording_directory(tmp_path / "recordings")
    core.video_recording_enabled = False
    core.cv_processing_enabled = False
    try:
        await core.load_experiment(experiment_path)
        with pytest.raises(RuntimeError, match="no box name"):
            await core.start_experiment()
        assert core.state is not SessionState.RUNNING
    finally:
        await core.shutdown()


def _fake_cameras(core: GliderCore, *camera_ids: str) -> None:
    """Put camera-less cameras into the core's multi-camera manager."""
    from unittest.mock import MagicMock

    from glider.vision.camera_manager import CameraManager, CameraSettings

    manager = core.multi_camera_manager
    for camera_id in camera_ids:
        camera = MagicMock(spec=CameraManager)
        camera.current_fps = 30.0
        manager._cameras[camera_id] = camera
        manager._camera_settings[camera_id] = CameraSettings(
            camera_index=int(camera_id.split("_")[1]), fps=30
        )
        manager._frame_callbacks[camera_id] = []
        if manager._primary_camera_id is None:
            manager._primary_camera_id = camera_id


@pytest.mark.asyncio
async def test_each_box_records_its_own_session(tmp_path: Path):
    """Own folder, subject, data CSV, event log, camera video and manifest per box."""
    import json

    import numpy as np

    from glider.core.experiment_session import Subject

    experiment_path = tmp_path / "boxes.glider"
    recordings = tmp_path / "run_001"

    authoring = GliderCore()
    await authoring.initialize()
    try:
        authoring.session.name = "Boxes"
        authoring.session.metadata.add_subject(Subject(subject_id="M001", name="Ada"))
        authoring.session.metadata.add_subject(Subject(subject_id="M002", name="Bo"))
        _add_box(authoring, "Box 1", 0.3)
        _add_box(authoring, "Box 2", 1.0)
        engine = authoring.flow_engine
        engine.get_node("Box 1-start")._state.update(camera="cam_0", subject="M001")
        engine.get_node("Box 2-start")._state.update(camera="cam_1", subject="M002")
        await authoring.save_experiment(experiment_path)
    finally:
        await authoring.shutdown()

    core = GliderCore()
    await core.initialize()
    core.set_recording_directory(recordings)
    core.cv_processing_enabled = False
    core.video_recording_enabled = True
    core.multi_camera_enabled = True
    _fake_cameras(core, "cam_0", "cam_1")
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    feeding = True

    async def feed():
        while feeding:
            for cid in ("cam_0", "cam_1"):
                core.multi_camera_manager._on_camera_frame(cid, frame, time.time())
            await asyncio.sleep(1 / 30)

    import time

    try:
        await core.load_experiment(experiment_path)
        feeder = asyncio.create_task(feed())
        await core.start_experiment()
        for _ in range(300):
            if core.state is SessionState.READY:
                break
            await asyncio.sleep(0.02)
        assert core.state is SessionState.READY
        feeding = False
        await feeder
        # The recorder finishes files on worker threads.
        await asyncio.sleep(1.5)
    finally:
        await core.shutdown()

    for box, subject, other in (("Box 1", "M001", "M002"), ("Box 2", "M002", "M001")):
        folder = recordings / box.replace(" ", "_")
        manifest = json.loads((folder / "box.json").read_text(encoding="utf-8"))
        assert manifest["box"] == box
        assert manifest["subject"]["subject_id"] == subject
        assert manifest["ended_by"] == "end"
        files = manifest["files"]
        for key in ("video", "frame_times", "data", "events"):
            assert files[key] and (folder / files[key]).exists(), (box, key, files)
        events = (folder / files["events"]).read_text(encoding="utf-8")
        assert f"# Box,{box}" in events and subject in events and other not in events
        data = (folder / files["data"]).read_text(encoding="utf-8")
        assert f"# Box,{box}" in data and subject in data

    m1 = json.loads((recordings / "Box_1" / "box.json").read_text(encoding="utf-8"))
    m2 = json.loads((recordings / "Box_2" / "box.json").read_text(encoding="utf-8"))
    # Box 1 ended at its own End: its session is shorter, and so is its video.
    assert m1["duration_s"] < m2["duration_s"]
    import cv2

    def frames(path: Path) -> int:
        cap = cv2.VideoCapture(str(path))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return n

    v1 = frames(recordings / "Box_1" / m1["files"]["video"])
    v2 = frames(recordings / "Box_2" / m2["files"]["video"])
    assert 0 < v1 < v2
    # Nothing box-specific leaked into the run folder's videos.
    assert not list(recordings.glob("*.mp4"))


@pytest.mark.asyncio
async def test_a_box_camera_that_is_not_connected_refuses_to_start(tmp_path: Path):
    experiment_path = tmp_path / "nocam.glider"
    authoring = GliderCore()
    await authoring.initialize()
    try:
        _add_box(authoring, "Box 1", 0.1)
        _add_box(authoring, "Box 2", 0.1)
        authoring.flow_engine.get_node("Box 2-start")._state.update(camera="cam_3")
        await authoring.save_experiment(experiment_path)
    finally:
        await authoring.shutdown()

    core = GliderCore()
    await core.initialize()
    core.set_recording_directory(tmp_path / "run")
    core.cv_processing_enabled = False
    core.video_recording_enabled = True
    core.multi_camera_enabled = True
    _fake_cameras(core, "cam_0")
    try:
        await core.load_experiment(experiment_path)
        with pytest.raises(RuntimeError, match="Box 2: camera cam_3 is not connected"):
            await core.start_experiment()
        assert core.state is not SessionState.RUNNING
    finally:
        await core.shutdown()

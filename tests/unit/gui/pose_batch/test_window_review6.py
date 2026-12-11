"""Batch Pose, Review 6 (LL-63 / LL-113).

Segmentation and detection models as the main tracker, the model picker, the
time left, where the CSVs went, the window size, device names and the arena
requirement. No model is loaded here, so nothing imports torch.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtCore import QObject, QRect, QSettings, QThread, Signal

from glider.gui.pose_batch import window as window_mod
from glider.gui.pose_batch._eta import EtaTracker, format_eta
from glider.gui.pose_batch.window import PoseBatchWindow
from glider.vision.pose.batch import BatchEvent, BatchResult, EventKind
from glider.vision.pose.spec import CENTROID, PoseModelMeta

from .test_window import _ready, _touch


@pytest.fixture
def settings(tmp_path, monkeypatch):
    """A throwaway QSettings file in place of the developer's own."""
    path = str(tmp_path / "settings.ini")
    monkeypatch.setattr(
        window_mod, "QSettings", lambda: QSettings(path, QSettings.Format.IniFormat)
    )
    return QSettings(path, QSettings.Format.IniFormat)


@pytest.fixture
def window(qtbot, settings):
    win = PoseBatchWindow()
    qtbot.addWidget(win)
    return win


@pytest.fixture
def captured(monkeypatch):
    """The kwargs ``_start_worker`` hands the worker, without running a thread."""
    seen = {}

    class StubWorker(QObject):
        progress = Signal(int, int)
        video_progress = Signal(int, int)
        log = Signal(str)
        finished = Signal(object)
        failed = Signal(str)

        def __init__(self, videos, model_path, names, **kwargs):
            super().__init__()
            seen.update(kwargs, names=names)

        def moveToThread(self, _thread):
            pass

        def run(self):
            pass

        def cancel(self):
            pass

    monkeypatch.setattr("glider.gui.pose_batch.worker.PoseBatchWorker", StubWorker)
    monkeypatch.setattr(QThread, "start", lambda self: None)
    return seen


SEGMENT = PoseModelMeta(kind="yolo", n_keypoints=0, task="segment")
DETECT = PoseModelMeta(kind="yolo", n_keypoints=0, task="detect")
POSE = PoseModelMeta(kind="yolo", n_keypoints=2, task="pose")
CLASSIFY = PoseModelMeta(kind="yolo", n_keypoints=0, task="classify")


def _remember(window, settings, names: str) -> None:
    """Leave names behind from an earlier pose run of this model."""
    settings.setValue(window._settings_key(), names)
    settings.sync()


# --------------------------------------------------------------------------
# segmentation / detection models (LL-113)
# --------------------------------------------------------------------------


def test_a_segmentation_model_needs_no_bodyparts(window, tmp_path):
    _ready(window, tmp_path, names="")
    window._apply_meta(SEGMENT)

    assert window._names_field.isHidden()
    assert window._edit_schema_button.isHidden()
    assert "Segmentation model" in window._names_status.text()
    assert "centroid" in window._names_status.text()
    assert window._run_button.isEnabled() is True
    assert window._steps.done()[0] is True


def test_a_detection_model_says_so(window, tmp_path):
    _ready(window, tmp_path, names="")
    window._apply_meta(DETECT)
    assert "Detection model" in window._names_status.text()
    assert window._run_button.isEnabled() is True


@pytest.mark.parametrize("meta", [SEGMENT, DETECT], ids=["segment", "detect"])
def test_a_point_model_still_needs_an_arena_for_every_video(window, tmp_path, meta):
    """Skipping the bodypart checks must not skip the arena check after them."""
    _touch(tmp_path / "v.mp4")
    window._model_path = tmp_path / "model.pt"
    window._sources.add_paths([tmp_path])
    window._apply_meta(meta)

    assert window._run_button.isEnabled() is False
    assert "need an arena drawn" in window._run_button.toolTip()


@pytest.mark.parametrize("meta", [SEGMENT, DETECT], ids=["segment", "detect"])
def test_a_point_model_still_needs_a_video(window, tmp_path, meta):
    window._model_path = tmp_path / "model.pt"
    window._apply_meta(meta)

    assert window._run_button.isEnabled() is False
    assert "Add at least one video" in window._run_button.toolTip()


def test_a_pose_model_still_needs_bodyparts(window, tmp_path):
    _ready(window, tmp_path, names="")
    window._apply_meta(POSE)  # generates kp0, kp1 from the count
    assert not window._names_field.isHidden()
    window._names_field.setText("")
    assert window._run_button.isEnabled() is False
    assert "bodypart names" in window._run_button.toolTip()
    assert window._steps.done()[0] is False


def test_remembered_names_are_not_applied_to_a_segmentation_model(window, settings, tmp_path):
    _ready(window, tmp_path, names="")
    _remember(window, settings, "nose, tail")
    window._apply_meta(SEGMENT)
    assert window._names_field.text() == ""
    assert "remembered" not in window._names_status.text()


def test_remembered_names_still_apply_to_a_pose_model(window, settings, tmp_path):
    _ready(window, tmp_path, names="")
    _remember(window, settings, "nose, tail")
    window._apply_meta(POSE)
    assert window._names_field.text() == "nose, tail"


def test_a_classifier_is_refused_when_chosen(window, tmp_path):
    _ready(window, tmp_path, names="a, b")
    window._apply_meta(CLASSIFY)
    assert window._run_button.isEnabled() is False
    assert "classification" in window._run_button.toolTip()
    assert "classification" in window._names_status.text()
    assert window._steps.done()[0] is False


def test_a_segmentation_run_sends_no_names_and_scores_zones_from_the_centroid(
    window, tmp_path, captured
):
    _ready(window, tmp_path, names="")
    window._apply_meta(SEGMENT)
    window._names_field.setText("leftover")  # hidden, and must not leak through
    window._filter_group.setChecked(True)
    window._start_worker()
    assert captured["names"] == []
    assert captured["model_task"] == "segment"
    assert captured["zone_keypoint"] == CENTROID
    assert captured["filtering"] is None


def test_a_pose_run_sends_its_names_and_the_default_zone_keypoint(window, tmp_path, captured):
    _ready(window, tmp_path, names="a, b")
    window._meta = POSE
    window._validate()
    window._start_worker()
    assert captured["names"] == ["a", "b"]
    assert captured["model_task"] == "pose"
    assert captured["zone_keypoint"] is None  # run_batch keeps its body_center default


def test_keypoint_smoothing_is_off_and_unlisted_for_a_segmentation_model(window, tmp_path):
    _ready(window, tmp_path, names="")
    window._filter_group.setChecked(True)
    assert "Smoothing on" in window._settings_summary.text()
    window._apply_meta(SEGMENT)
    window._validate()
    assert window._filter_group.isEnabled() is False
    assert "Smoothing on" not in window._settings_summary.text()


def test_switching_back_to_a_pose_model_shows_the_bodyparts_again(window, tmp_path, monkeypatch):
    monkeypatch.setattr(window, "_start_meta_read", lambda: None)
    _ready(window, tmp_path, names="")
    window._apply_meta(SEGMENT)
    window.set_model(tmp_path / "pose.pt")
    assert not window._names_field.isHidden()
    assert window._filter_group.isEnabled()


# --------------------------------------------------------------------------
# the model picker
# --------------------------------------------------------------------------


def test_set_model_does_what_choosing_a_file_does(window, tmp_path, monkeypatch, qtbot):
    monkeypatch.setattr(window_mod, "read_pose_model_meta", lambda path: SEGMENT)
    model = tmp_path / "trained" / "best.pt"
    window.set_model(model)

    assert window._model_field.text() == "best.pt"
    assert window._model_field.toolTip() == str(model)
    assert window._model_button.text() == "Change model…"
    qtbot.waitUntil(lambda: window._meta is SEGMENT, timeout=5000)
    assert "Segmentation model" in window._names_status.text()


def test_the_picker_is_titled_for_every_model_and_starts_in_the_last_folder(
    window, tmp_path, monkeypatch
):
    calls = []
    folder = tmp_path / "models"
    folder.mkdir()

    def pick(parent, title, start, filters):
        calls.append((title, start))
        return str(folder / "best.pt"), ""

    monkeypatch.setattr(window_mod.QFileDialog, "getOpenFileName", pick)
    monkeypatch.setattr(window, "_start_meta_read", lambda: None)
    window._choose_model()
    window._choose_model()

    assert calls[0][0] == "Select a YOLO model (pose, segmentation or detection)"
    assert calls[0][1] == ""
    assert Path(calls[1][1]) == folder
    assert window._model_path == folder / "best.pt"


# --------------------------------------------------------------------------
# time left
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("seconds", "text"),
    [
        (None, ""),
        (12, "less than a minute left"),
        (61, "about 1 min left"),
        (240, "about 4 min left"),
        (2 * 3600, "about 2 h left"),
        (2 * 3600 + 600, "about 2 h 10 min left"),
    ],
)
def test_format_eta(seconds, text):
    assert format_eta(seconds) == text


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_eta_from_the_time_per_frame_so_far():
    clock = _Clock()
    eta = EtaTracker(clock)
    eta.start_batch(3)
    eta.start_video(0)
    clock.now = 10.0
    eta.frames(100, 400)  # 0.1 s a frame
    assert eta.video_seconds_left() == pytest.approx(30.0)
    # This video's 30 s, then two more of the same length at the same rate.
    assert eta.batch_seconds_left() == pytest.approx(30.0 + 2 * 40.0)


def test_eta_waits_until_the_rate_has_settled():
    clock = _Clock()
    eta = EtaTracker(clock)
    eta.start_batch(1)
    eta.start_video(0)
    clock.now = 1.0
    eta.frames(5, 400)
    assert eta.video_seconds_left() is None
    assert eta.batch_seconds_left() is None


def test_the_window_shows_time_left_on_both_bars(window, tmp_path, captured, monkeypatch):
    clock = _Clock()
    window._eta = EtaTracker(clock)
    _ready(window, tmp_path)
    window._start_worker()
    window._on_progress(0, 1)
    clock.now = 60.0
    window._on_video_progress(100, 500)  # 0.6 s a frame, 400 to go: 4 min
    assert window._video_bar.format() == "%v / %m frames · about 4 min left"
    assert window._overall_bar.format() == "%v / %m videos · about 4 min left"


def test_the_worker_throttles_on_perf_counter(monkeypatch, tmp_path):
    from glider.gui.pose_batch import worker as worker_mod

    monkeypatch.setattr(
        worker_mod.time, "monotonic", lambda: pytest.fail("monotonic ticks every 15.6 ms")
    )
    worker = worker_mod.PoseBatchWorker([tmp_path / "a.mp4"], tmp_path / "m.pt", ["a"])
    worker._on_frame(1, 10)


# --------------------------------------------------------------------------
# where the CSVs went
# --------------------------------------------------------------------------


def test_the_log_names_the_full_path(tmp_path):
    from glider.gui.pose_batch.worker import PoseBatchWorker

    worker = PoseBatchWorker([tmp_path / "a.mp4"], tmp_path / "m.pt", ["a"])
    lines = []
    worker.log.connect(lines.append)
    output = tmp_path / "aDLC_m.csv"
    worker._on_event(BatchEvent(EventKind.WROTE, tmp_path / "a.mp4", 0, 1, output=output))
    assert lines == [f"    wrote {output}"]


def test_finishing_says_where_the_csvs_are_and_opens_the_folder(
    window, tmp_path, captured, monkeypatch
):
    opened = []
    monkeypatch.setattr(
        window_mod.QDesktopServices, "openUrl", lambda url: opened.append(url.toLocalFile())
    )
    _ready(window, tmp_path)
    window._start_worker()
    videos = [tmp_path / "a" / "v1.mp4", tmp_path / "b" / "v2.mp4"]
    window._on_finished(BatchResult(completed=videos))

    assert window._result_label.text() == "Done: 2 CSVs written beside their videos"
    assert not window._result_label.isHidden()
    assert not window._open_folder_button.isHidden()
    assert str(tmp_path) in window._log.toPlainText()
    window._open_folder_button.click()
    assert Path(opened[0]) == tmp_path


def test_a_batch_that_wrote_nothing_offers_no_folder(window, tmp_path, captured):
    _ready(window, tmp_path)
    window._start_worker()
    window._on_finished(BatchResult(cancelled=True))
    assert window._open_folder_button.isHidden()


# --------------------------------------------------------------------------
# size, devices, arena requirement
# --------------------------------------------------------------------------


def test_the_window_opens_inside_a_1280x800_screen(qtbot, settings, monkeypatch):
    available = QRect(0, 0, 1280, 752)  # 800 less a taskbar
    monkeypatch.setattr("glider.gui.shell.app_shell.primary_available_geometry", lambda: available)
    win = PoseBatchWindow()
    qtbot.addWidget(win)
    assert available.contains(win.geometry())
    assert win.minimumWidth() == 940


def test_devices_have_names_and_keep_their_values(window, tmp_path, captured):
    combo = window._device_combo
    assert [combo.itemData(i) for i in range(combo.count())] == ["auto", "cpu", "cuda", "mps"]
    assert combo.itemText(0) == "Automatic (GPU if there is one)"
    assert combo.itemText(2) == "NVIDIA GPU (CUDA)"

    combo.setCurrentIndex(2)
    assert "NVIDIA GPU (CUDA)" in window._settings_summary.text()
    _ready(window, tmp_path)
    window._start_worker()
    assert captured["device"] == "cuda"


def test_automatic_sends_no_device(window, tmp_path, captured):
    _ready(window, tmp_path)
    window._start_worker()
    assert captured["device"] is None
    assert window._settings_summary.text() == ""


def test_the_arena_requirement_says_why(window, tmp_path):
    _ready(window, tmp_path)
    window._calibrations.discard_arena(window._videos[0])
    window._validate()
    tip = window._run_button.toolTip()
    assert "still need an arena drawn" in tip
    assert "px per cm" in tip


def test_the_worker_forwards_the_task_only_when_there_is_one(tmp_path, monkeypatch):
    from glider.gui.pose_batch.worker import PoseBatchWorker

    seen = []

    def fake_run_batch(videos, model_path, names, **kwargs):
        seen.append(kwargs)
        return BatchResult()

    monkeypatch.setattr("glider.vision.pose.batch.run_batch", fake_run_batch)
    PoseBatchWorker([tmp_path / "a.mp4"], tmp_path / "m.pt", ["a"]).run()
    PoseBatchWorker(
        [tmp_path / "a.mp4"], tmp_path / "m.pt", [], model_task="segment", zone_keypoint=CENTROID
    ).run()
    assert "model_task" not in seen[0] and "zone_keypoint" not in seen[0]
    assert seen[1]["model_task"] == "segment"
    assert seen[1]["zone_keypoint"] == CENTROID

"""Camera backends from plugins (glider.camera_backend) and CameraManager's use of them."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from glider.vision import camera_backends
from glider.vision.camera_backends import (
    PLUGIN_INDEX_BASE,
    SLOT_SIZE,
    BackendCamera,
    CameraBackend,
    load_camera_backends,
)
from glider.vision.camera_manager import CameraManager, CameraSettings, CameraState


class FakeCapture:
    """cv2.VideoCapture-shaped capture delivering grey frames."""

    def __init__(self, size=(320, 240)):
        self.size = size
        self.opened = True
        self.released = False
        self.sets: list[tuple[int, float]] = []

    def isOpened(self):
        return self.opened

    def getBackendName(self):
        return "FAKE"

    def grab(self):
        return self.opened

    def retrieve(self):
        w, h = self.size
        return True, np.full((h, w), 7, np.uint8)

    def read(self):
        return self.retrieve()

    def get(self, prop):
        return {
            cv2.CAP_PROP_FRAME_WIDTH: self.size[0],
            cv2.CAP_PROP_FRAME_HEIGHT: self.size[1],
        }.get(prop, 0.0)

    def set(self, prop, value):
        self.sets.append((prop, value))
        return prop == cv2.CAP_PROP_EXPOSURE

    def release(self):
        self.released = True
        self.opened = False


class FakeBackend:
    def __init__(self, name="fake", ids=("B", "A"), fail_open=False):
        self.name = name
        self.ids = list(ids)
        self.fail_open = fail_open
        self.opened: list[tuple[str, CameraSettings]] = []
        self.captures: list[FakeCapture] = []

    def enumerate(self):
        return [BackendCamera(device_id=i, name=f"{self.name} {i}") for i in sorted(self.ids)]

    def open(self, device_id, settings):
        if self.fail_open:
            raise RuntimeError("no")
        self.opened.append((device_id, settings))
        cap = FakeCapture()
        self.captures.append(cap)
        return cap


class EP:
    def __init__(self, name, factory):
        self.name = name
        self._factory = factory

    def load(self):
        return self._factory


@pytest.fixture
def backends():
    def install(*items):
        camera_backends.set_camera_backends(list(items))
        return items

    yield install
    camera_backends.set_camera_backends(None)


def test_backend_protocol():
    assert isinstance(FakeBackend(), CameraBackend)


def test_load_skips_broken_missing_and_duplicate_backends():
    def boom():
        raise RuntimeError("bad plugin")

    found = load_camera_backends(
        [
            EP("z", lambda: FakeBackend("zeta")),
            EP("broken", boom),
            EP("absent", lambda: None),
            EP("junk", lambda: object()),
            EP("a", lambda: FakeBackend("alpha")),
            EP("dup", lambda: FakeBackend("alpha")),
        ]
    )
    assert [b.name for b in found] == ["alpha", "zeta"]


def test_indices_by_backend_slot_and_listed_order(backends):
    a, b = FakeBackend("alpha", ids=("2", "1")), FakeBackend("beta", ids=("x",))
    backends(b, a)
    listed = camera_backends.enumerate_plugin_cameras()
    assert [(i, c.device_id) for i, c in listed] == [
        (PLUGIN_INDEX_BASE, "1"),
        (PLUGIN_INDEX_BASE + 1, "2"),
        (PLUGIN_INDEX_BASE + SLOT_SIZE, "x"),
    ]
    assert camera_backends.resolve_plugin_index(PLUGIN_INDEX_BASE + 1) == (a, "2")


def test_skipped_indices_keep_their_number(backends):
    backends(FakeBackend(ids=("1", "2")))
    listed = camera_backends.enumerate_plugin_cameras(skip_indices=[PLUGIN_INDEX_BASE])
    assert [(i, c.device_id) for i, c in listed] == [(PLUGIN_INDEX_BASE + 1, "2")]


def test_resolve_enumerates_on_a_miss(backends):
    """A saved experiment reopens by index before any camera list was made."""
    fake = FakeBackend(ids=("A",))
    backends(fake)
    assert camera_backends.resolve_plugin_index(PLUGIN_INDEX_BASE) == (fake, "A")
    assert camera_backends.resolve_plugin_index(PLUGIN_INDEX_BASE + 5) is None


def test_failing_backend_does_not_break_listing(backends):
    class Broken(FakeBackend):
        def enumerate(self):
            raise RuntimeError("sdk crashed")

    backends(Broken("aaa"), FakeBackend("bbb", ids=("1",)))
    listed = camera_backends.enumerate_plugin_cameras()
    assert [c.device_id for _, c in listed] == ["1"]


def test_enumerate_cameras_appends_plugin_cameras(backends, monkeypatch):
    backends(FakeBackend(ids=("S1",)))
    monkeypatch.setattr(cv2, "VideoCapture", lambda *a, **k: _Closed())
    monkeypatch.setattr("glider.vision.camera_manager._get_windows_camera_names", lambda: [])
    cams = CameraManager.enumerate_cameras(max_cameras=2)
    assert [(c.index, c.name) for c in cams] == [(PLUGIN_INDEX_BASE, "fake S1")]
    assert cams[0].resolutions  # common sizes when the backend gives none


class _Closed(FakeCapture):
    def isOpened(self):
        return False

    def release(self):
        pass


def test_connect_stream_and_release_plugin_camera(backends):
    fake = FakeBackend(ids=("S1",))
    backends(fake)
    cam = CameraManager()
    settings = CameraSettings(camera_index=PLUGIN_INDEX_BASE, resolution=(640, 480), fps=30)
    assert cam.connect(settings)
    assert cam.state == CameraState.CONNECTED
    assert fake.opened[0][0] == "S1"
    # The size the camera delivers, not the one asked for.
    assert cam.settings.resolution == (320, 240)
    # Image controls reach the capture.
    assert any(p == cv2.CAP_PROP_AUTO_EXPOSURE for p, _ in fake.captures[0].sets)
    assert cam._hardware_paced
    frame = cam.capture_single_frame()
    assert frame.shape == (240, 320, 3)  # grey made BGR like other mono cameras
    cam.disconnect()
    assert fake.captures[0].released
    assert not cam._hardware_paced


def test_connect_failure_sets_error(backends):
    backends(FakeBackend(ids=("S1",), fail_open=True))
    cam = CameraManager()
    assert not cam.connect(CameraSettings(camera_index=PLUGIN_INDEX_BASE))
    assert cam.state == CameraState.ERROR


def test_connect_unknown_plugin_index_fails(backends):
    backends()
    cam = CameraManager()
    assert not cam.connect(CameraSettings(camera_index=PLUGIN_INDEX_BASE + 3))
    assert cam.state == CameraState.ERROR

"""glider-spinnaker against a fake PySpin (no SDK or camera needed)."""

from __future__ import annotations

import math
import types

import cv2
import numpy as np
import pytest
from glider_spinnaker import backend as backend_mod
from glider_spinnaker.backend import SpinnakerBackend
from glider_spinnaker.capture import (
    SpinnakerCapture,
    choose_binning,
    exposure_to_us,
    us_to_exposure,
)


class Settings(types.SimpleNamespace):
    def __init__(self, resolution=(640, 480), fps=30, pixel_format=None):
        super().__init__(resolution=resolution, fps=fps, pixel_format=pixel_format)


# -- fake PySpin --------------------------------------------------------------


class Node:
    def __init__(self, value, lo=0, hi=None, inc=1, writable=True, getter=None):
        self.value, self.lo, self.hi, self.inc = value, lo, hi, inc
        self.writable = writable
        self.getter = getter
        self.history = []

    def GetValue(self):
        return self.getter() if self.getter else self.value

    def SetValue(self, v):
        if not self.writable:
            raise RuntimeError("not writable")
        self.value = v
        self.history.append(v)

    def GetMin(self):
        return self.lo

    def GetMax(self):
        return self.hi if self.hi is not None else self.GetValue()

    def GetInc(self):
        return self.inc


class Entry:
    def __init__(self, symbolic, value):
        self.symbolic, self.value = symbolic, value

    def GetSymbolic(self):
        return self.symbolic

    def GetValue(self):
        return self.value


class Enum:
    def __init__(self, current, symbols):
        self.entries = [Entry(s, i) for i, s in enumerate(symbols)]
        self.current = symbols.index(current)
        self.writable = True

    def GetEntryByName(self, name):
        return next((e for e in self.entries if e.symbolic == name), None)

    def SetIntValue(self, v):
        self.current = v

    def GetCurrentEntry(self):
        return self.entries[self.current]

    def GetEntries(self):
        return list(self.entries)


class Image:
    def __init__(self, array, incomplete=False):
        self.array, self.incomplete, self.released = array, incomplete, False

    def IsIncomplete(self):
        return self.incomplete

    def GetNDArray(self):
        return self.array

    def Release(self):
        self.released = True


class FakeCam:
    SENSOR = (2448, 2048)

    def __init__(self, serial="26204334", formats=("Mono8", "Mono16"), current="Mono16"):
        self.serial = serial
        self.initialized = False
        self.acquiring = False
        self.images: list = []
        self.TLDevice = types.SimpleNamespace(
            DeviceSerialNumber=Node(serial), DeviceModelName=Node("Blackfly S BFS-U3-51S5M")
        )
        self.TLStream = types.SimpleNamespace(
            StreamBufferHandlingMode=Enum("OldestFirst", ["OldestFirst", "NewestOnly"])
        )
        self.AcquisitionMode = Enum("SingleFrame", ["Continuous", "SingleFrame"])
        self.PixelFormat = Enum(current, list(formats))
        self.BinningHorizontal = Node(1, 1, 4)
        self.BinningVertical = Node(1, 1, 4)
        self.WidthMax = Node(
            0, writable=False, getter=lambda: self.SENSOR[0] // self.BinningHorizontal.value
        )
        self.HeightMax = Node(
            0, writable=False, getter=lambda: self.SENSOR[1] // self.BinningVertical.value
        )
        self.Width = Node(100, 4, None, 4)
        self.Width.hi = None
        self.Height = Node(100, 2, None, 2)
        self.OffsetX = Node(8, 0, 100)
        self.OffsetY = Node(8, 0, 100)
        self.AcquisitionFrameRateEnable = Node(False)
        self.AcquisitionFrameRate = Node(10.0, 1.0, 75.79)
        self.ExposureAuto = Enum("Continuous", ["Off", "Once", "Continuous"])
        self.ExposureTime = Node(15000.0, 6.0, 30_000_000.0)
        self.GainAuto = Enum("Continuous", ["Off", "Once", "Continuous"])
        self.Gain = Node(0.0, 0.0, 48.0)
        # Width/Height max follow the binning.
        self.Width.GetMax = lambda: self.WidthMax.GetValue()
        self.Height.GetMax = lambda: self.HeightMax.GetValue()

    def Init(self):
        self.initialized = True

    def DeInit(self):
        self.initialized = False

    def IsInitialized(self):
        return self.initialized

    def IsValid(self):
        return True

    def BeginAcquisition(self):
        self.acquiring = True

    def EndAcquisition(self):
        self.acquiring = False

    def GetNextImage(self, timeout):
        if not self.images:
            raise RuntimeError("timeout")
        return self.images.pop(0)


class CamList:
    def __init__(self, cams):
        self.cams = cams
        self.cleared = False

    def GetSize(self):
        return len(self.cams)

    def GetByIndex(self, i):
        return self.cams[i]

    def GetBySerial(self, serial):
        return next((c for c in self.cams if c.serial == serial), None)

    def Clear(self):
        self.cleared = True


def make_pyspin(cams):
    system = types.SimpleNamespace(GetCameras=lambda: CamList(cams), ReleaseInstance=lambda: None)

    def available(node):
        return node is not None

    def writable(node):
        return getattr(node, "writable", True)

    return types.SimpleNamespace(
        System=types.SimpleNamespace(GetInstance=lambda: system),
        IsAvailable=available,
        IsReadable=available,
        IsWritable=writable,
        CEnumEntryPtr=lambda e: e,
    )


@pytest.fixture
def cam():
    return FakeCam()


@pytest.fixture
def pyspin(cam):
    return make_pyspin([cam])


# -- pure helpers -------------------------------------------------------------


def test_exposure_conversion():
    assert exposure_to_us(-5) == pytest.approx(31250.0)
    assert exposure_to_us(0) == 1e6
    assert exposure_to_us(2500) == 2500.0
    assert us_to_exposure(31250.0) == pytest.approx(-5)
    assert math.isfinite(us_to_exposure(0))


@pytest.mark.parametrize(
    "requested, factor",
    [((640, 480), 2), ((600, 500), 4), ((1920, 1080), 1), ((4000, 3000), 1), ((1224, 1024), 2)],
)
def test_choose_binning(requested, factor):
    assert choose_binning((2448, 2048), requested, supported=4) == factor


def test_choose_binning_respects_supported():
    assert choose_binning((2448, 2048), (320, 240), supported=2) == 2


# -- capture --------------------------------------------------------------------


def test_open_configures_stream(cam, pyspin):
    cap = SpinnakerCapture(pyspin, cam, Settings(resolution=(640, 480), fps=30))
    assert cap.isOpened() and cam.initialized and cam.acquiring
    assert cam.AcquisitionMode.GetCurrentEntry().GetSymbolic() == "Continuous"
    assert cam.TLStream.StreamBufferHandlingMode.GetCurrentEntry().GetSymbolic() == "NewestOnly"
    assert cam.PixelFormat.GetCurrentEntry().GetSymbolic() == "Mono8"
    # 2x binning keeps the field of view and gives at least 640x480.
    assert (cam.BinningHorizontal.value, cam.BinningVertical.value) == (2, 2)
    assert (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == (1224, 1024)
    assert (cam.OffsetX.value, cam.OffsetY.value) == (0, 0)
    assert cam.AcquisitionFrameRateEnable.value is True
    assert cap.get(cv2.CAP_PROP_FPS) == 30.0
    assert cap.getBackendName() == "SPINNAKER"


def test_frame_rate_is_clamped(cam, pyspin):
    SpinnakerCapture(pyspin, cam, Settings(fps=500))
    assert cam.AcquisitionFrameRate.value == pytest.approx(75.79)


def test_grab_copies_and_releases_the_buffer(cam, pyspin):
    cap = SpinnakerCapture(pyspin, cam, Settings())
    buf = np.arange(12, dtype=np.uint8).reshape(3, 4)
    image = Image(buf)
    cam.images = [Image(buf, incomplete=True), image]
    assert not cap.grab()  # incomplete frame
    ok, frame = cap.read()
    assert ok and image.released
    buf[:] = 0  # the driver reuses its buffer
    assert frame.sum() == sum(range(12))
    assert cap.read() == (False, None)  # timeout


def test_bayer_frames_become_bgr():
    cam = FakeCam(formats=("BayerRG8", "Mono8"), current="BayerRG8")
    cap = SpinnakerCapture(make_pyspin([cam]), cam, Settings(pixel_format="BayerRG8"))
    cam.images = [Image(np.zeros((4, 6), np.uint8))]
    ok, frame = cap.read()
    assert ok and frame.shape == (4, 6, 3)


def test_exposure_and_gain_controls(cam, pyspin):
    cap = SpinnakerCapture(pyspin, cam, Settings())
    assert cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.0)
    assert cam.ExposureAuto.GetCurrentEntry().GetSymbolic() == "Off"
    assert cap.set(cv2.CAP_PROP_EXPOSURE, -6)
    assert cam.ExposureTime.value == pytest.approx(15625.0)
    assert cap.get(cv2.CAP_PROP_EXPOSURE) == pytest.approx(-6)
    assert cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1.0)
    assert cap.get(cv2.CAP_PROP_AUTO_EXPOSURE) == 1.0
    assert cap.set(cv2.CAP_PROP_GAIN, 12.0)
    assert cam.GainAuto.GetCurrentEntry().GetSymbolic() == "Off" and cam.Gain.value == 12.0
    # UVC controls the camera does not have.
    assert not cap.set(cv2.CAP_PROP_BRIGHTNESS, 128)
    assert not cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)


def test_release_is_idempotent(cam, pyspin):
    cap = SpinnakerCapture(pyspin, cam, Settings())
    cap.release()
    cap.release()
    assert not cap.isOpened() and not cam.acquiring and not cam.initialized
    assert not cap.grab()


def test_failed_open_cleans_up(cam, pyspin):
    def boom():
        raise RuntimeError("camera in use")

    cam.BeginAcquisition = boom
    cap = SpinnakerCapture(pyspin, cam, Settings())
    assert not cap.isOpened() and not cam.initialized


# -- backend --------------------------------------------------------------------


def test_enumerate_lists_by_serial_without_init():
    cams = [FakeCam("222"), FakeCam("111")]
    found = SpinnakerBackend(make_pyspin(cams)).enumerate()
    assert [c.device_id for c in found] == ["111", "222"]
    assert found[0].name == "Blackfly S BFS-U3-51S5M (111)"
    assert not any(c.initialized for c in cams)


def test_open_by_serial():
    cams = [FakeCam("111"), FakeCam("222")]
    cap = SpinnakerBackend(make_pyspin(cams)).open("222", Settings())
    assert cap.isOpened() and cams[1].acquiring and not cams[0].initialized
    assert SpinnakerBackend(make_pyspin(cams)).open("999", Settings()) is None


def test_factory_without_pyspin(monkeypatch):
    monkeypatch.setattr(backend_mod, "_import_pyspin", lambda: None)
    assert backend_mod.backend() is None


def test_factory_with_pyspin(monkeypatch, pyspin):
    monkeypatch.setattr(backend_mod, "_import_pyspin", lambda: pyspin)
    made = backend_mod.backend()
    from glider.vision.camera_backends import CameraBackend

    assert isinstance(made, CameraBackend) and made.name == "spinnaker"

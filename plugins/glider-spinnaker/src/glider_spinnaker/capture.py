"""A Spinnaker camera behind the ``cv2.VideoCapture`` interface GLIDER reads.

The stream (pixel format, binning, frame rate) is set when the capture opens,
before acquisition starts; GLIDER reconnects to change it. Exposure, gain and
frame rate can also be changed while streaming through :meth:`set`.

Exposure follows the convention of GLIDER's settings dialog, which is OpenCV's
DirectShow one: a value of 0 or below is log2 of the exposure in seconds
(-5 = 1/32 s = 31.25 ms); a positive value is taken as microseconds.
"""

from __future__ import annotations

import logging
import math
import threading

import cv2
import numpy as np

logger = logging.getLogger(__name__)

#: How long one grab waits for a frame. Well under the 2 s GLIDER gives a
#: capture loop to stop, and above any frame period that is worth streaming.
GRAB_TIMEOUT_MS = 1000

#: Binning factors tried, largest first.
BINNING_FACTORS = (4, 2)

#: GenICam Bayer names -> OpenCV conversion. OpenCV names a Bayer pattern by
#: the second row's first two pixels, so the letters are shifted by one.
_BAYER_TO_BGR = {
    "BayerRG8": cv2.COLOR_BayerBG2BGR,
    "BayerGB8": cv2.COLOR_BayerGR2BGR,
    "BayerGR8": cv2.COLOR_BayerGB2BGR,
    "BayerBG8": cv2.COLOR_BayerRG2BGR,
}

#: Formats GLIDER can use as they come, in order of preference. Mono8 first:
#: a mono camera's native format and a third of BGR8's USB bandwidth.
_PREFERRED_FORMATS = ("Mono8", "BGR8", *_BAYER_TO_BGR)


def exposure_to_us(value: float) -> float:
    """GLIDER's exposure setting (log2 seconds if <= 0, else µs) in microseconds."""
    return 1e6 * (2.0**value) if value <= 0 else float(value)


def us_to_exposure(us: float) -> float:
    """Microseconds as log2 seconds, the way :meth:`SpinnakerCapture.get` reports it."""
    return math.log2(us / 1e6) if us > 0 else 0.0


def choose_binning(sensor: tuple[int, int], requested: tuple[int, int], supported: int) -> int:
    """The largest binning that still gives at least the requested size.

    Binning keeps the whole field of view (cropping to the requested size would
    lose arena) and cuts USB bandwidth. A request at or above the sensor size
    gets the full sensor.
    """
    sw, sh = sensor
    rw, rh = requested
    for f in BINNING_FACTORS:
        if f <= supported and sw // f >= rw and sh // f >= rh:
            return f
    return 1


class SpinnakerCapture:
    """One opened Spinnaker camera, read like ``cv2.VideoCapture``."""

    def __init__(self, pyspin, cam, settings, *, on_release=None):
        self._ps = pyspin
        self._cam = cam
        self._on_release = on_release
        self._opened = False
        self._acquiring = False
        self._frame: np.ndarray | None = None
        self._pixel_format = ""
        self._lock = threading.Lock()  # release() against a grab on another thread
        try:
            self._cam.Init()
            self._configure(settings)
            self._cam.BeginAcquisition()
            self._acquiring = True
            self._opened = True
        except Exception:
            logger.exception("Spinnaker camera could not be opened")
            self.release()

    # -- node helpers ---------------------------------------------------------

    def _node(self, name: str, nodemap=None):
        node = getattr(nodemap if nodemap is not None else self._cam, name, None)
        if node is None or not self._ps.IsAvailable(node):
            return None
        return node

    def _writable(self, name: str, nodemap=None):
        node = self._node(name, nodemap)
        return node if node is not None and self._ps.IsWritable(node) else None

    def _readable(self, name: str, nodemap=None):
        node = self._node(name, nodemap)
        return node if node is not None and self._ps.IsReadable(node) else None

    def _set_enum(self, name: str, symbolic: str, nodemap=None) -> bool:
        node = self._writable(name, nodemap)
        if node is None:
            return False
        entry = node.GetEntryByName(symbolic)
        if entry is None or not self._ps.IsReadable(entry):
            return False
        node.SetIntValue(entry.GetValue())
        return True

    def _get_enum(self, name: str) -> str | None:
        node = self._readable(name)
        return None if node is None else node.GetCurrentEntry().GetSymbolic()

    def _set_number(self, name: str, value: float) -> float | None:
        """Set a float or int node, clamped (and stepped) to what it accepts."""
        node = self._writable(name)
        if node is None:
            return None
        value = min(max(value, node.GetMin()), node.GetMax())
        if isinstance(node.GetValue(), int):
            inc = max(int(node.GetInc()), 1) if hasattr(node, "GetInc") else 1
            lo = int(node.GetMin())
            value = lo + (int(value) - lo) // inc * inc
        node.SetValue(value)
        return value

    def _get_number(self, name: str) -> float | None:
        node = self._readable(name)
        return None if node is None else node.GetValue()

    def _enum_symbols(self, name: str) -> list[str]:
        node = self._readable(name)
        if node is None:
            return []
        # GetEntries gives plain INodes; the entry interface needs the cast.
        entries = (self._ps.CEnumEntryPtr(e) for e in node.GetEntries())
        return [e.GetSymbolic() for e in entries if self._ps.IsReadable(e)]

    # -- configuration --------------------------------------------------------

    def _configure(self, settings) -> None:
        if self._get_enum("AcquisitionMode") != "Continuous":
            self._set_enum("AcquisitionMode", "Continuous")

        # The newest frame only, like OpenCV with buffer size 1: a loop that
        # falls behind drops frames instead of building latency.
        stream = getattr(self._cam, "TLStream", None)
        if stream is not None:
            self._set_enum("StreamBufferHandlingMode", "NewestOnly", stream)

        self._choose_pixel_format(getattr(settings, "pixel_format", None))
        self._set_geometry(tuple(settings.resolution))
        self.set_frame_rate(float(settings.fps))

    def _choose_pixel_format(self, wanted: str | None) -> None:
        available = self._enum_symbols("PixelFormat")
        choices = ([wanted] if wanted else []) + list(_PREFERRED_FORMATS)
        for fmt in choices:
            if fmt in available and (
                fmt == self._get_enum("PixelFormat") or self._set_enum("PixelFormat", fmt)
            ):
                self._pixel_format = fmt
                return
        self._pixel_format = self._get_enum("PixelFormat") or ""
        logger.warning(
            "Spinnaker camera offers none of %s (has %s); using %s",
            _PREFERRED_FORMATS,
            available,
            self._pixel_format,
        )

    def _set_geometry(self, requested: tuple[int, int]) -> None:
        for name in ("OffsetX", "OffsetY"):
            self._set_number(name, 0)
        for name in ("BinningHorizontal", "BinningVertical"):
            self._set_number(name, 1)
        sensor = (int(self._get_number("WidthMax") or 0), int(self._get_number("HeightMax") or 0))
        if min(sensor) > 0:
            node = self._writable("BinningHorizontal")
            supported = int(node.GetMax()) if node is not None else 1
            factor = choose_binning(sensor, requested, supported)
            if factor > 1:
                try:
                    for name in ("BinningHorizontal", "BinningVertical"):
                        self._set_number(name, factor)
                except Exception:
                    logger.info("Binning %d refused; using the full sensor", factor, exc_info=True)
                    for name in ("BinningHorizontal", "BinningVertical"):
                        self._set_number(name, 1)
        # Width/HeightMax follow the binning just set.
        self._set_number("Width", self._get_number("WidthMax") or 0)
        self._set_number("Height", self._get_number("HeightMax") or 0)

    def set_frame_rate(self, fps: float) -> bool:
        # Older models let the camera pick its own rate unless told not to.
        self._set_enum("AcquisitionFrameRateAuto", "Off")
        node = self._writable("AcquisitionFrameRateEnable")
        if node is not None:
            node.SetValue(True)
        return self._set_number("AcquisitionFrameRate", fps) is not None

    # -- cv2.VideoCapture interface ---------------------------------------------

    def isOpened(self) -> bool:  # noqa: N802 - cv2 interface
        return self._opened

    def getBackendName(self) -> str:  # noqa: N802 - cv2 interface
        return "SPINNAKER"

    def grab(self) -> bool:
        with self._lock:
            if not self._acquiring:
                return False
            try:
                image = self._cam.GetNextImage(GRAB_TIMEOUT_MS)
            except Exception as e:  # timeout, or the camera went away
                logger.debug("Spinnaker grab failed: %s", e)
                return False
            try:
                if image.IsIncomplete():
                    return False
                # The array is a view of the driver's buffer: copy before release.
                frame = np.array(image.GetNDArray(), copy=True)
            finally:
                image.Release()
        conversion = _BAYER_TO_BGR.get(self._pixel_format)
        if conversion is not None:
            frame = cv2.cvtColor(frame, conversion)
        elif self._pixel_format == "BGR8" and frame.ndim == 3:
            frame = np.ascontiguousarray(frame)
        self._frame = frame
        return True

    def retrieve(self) -> tuple[bool, np.ndarray | None]:
        frame, self._frame = self._frame, None
        return frame is not None, frame

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self.grab():
            return False, None
        return self.retrieve()

    def get(self, prop_id: int) -> float:
        try:
            if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
                return float(self._get_number("Width") or 0)
            if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
                return float(self._get_number("Height") or 0)
            if prop_id == cv2.CAP_PROP_FPS:
                resulting = self._get_number("AcquisitionResultingFrameRate")
                return float(resulting or self._get_number("AcquisitionFrameRate") or 0)
            if prop_id == cv2.CAP_PROP_AUTO_EXPOSURE:
                return 0.0 if self._get_enum("ExposureAuto") in (None, "Off") else 1.0
            if prop_id == cv2.CAP_PROP_EXPOSURE:
                return us_to_exposure(float(self._get_number("ExposureTime") or 0))
            if prop_id == cv2.CAP_PROP_GAIN:
                return float(self._get_number("Gain") or 0)
            if prop_id == cv2.CAP_PROP_BUFFERSIZE:
                return 1.0
        except Exception:
            logger.debug("Spinnaker get(%s) failed", prop_id, exc_info=True)
        return 0.0

    def set(self, prop_id: int, value: float) -> bool:
        try:
            if prop_id == cv2.CAP_PROP_FPS:
                return self.set_frame_rate(float(value))
            if prop_id == cv2.CAP_PROP_AUTO_EXPOSURE:
                return self._set_enum("ExposureAuto", "Continuous" if value >= 0.5 else "Off")
            if prop_id == cv2.CAP_PROP_EXPOSURE:
                self._set_enum("ExposureAuto", "Off")
                return self._set_number("ExposureTime", exposure_to_us(float(value))) is not None
            if prop_id == cv2.CAP_PROP_GAIN:
                self._set_enum("GainAuto", "Off")
                return self._set_number("Gain", float(value)) is not None
        except Exception:
            logger.debug("Spinnaker set(%s, %s) failed", prop_id, value, exc_info=True)
            return False
        # Size, format and the UVC image controls (brightness, contrast,
        # saturation, focus) are not settable here: the stream is fixed at open.
        return False

    def release(self) -> None:
        with self._lock:
            cam, self._cam = self._cam, None
            self._opened = False
            if cam is None:
                return
            if self._acquiring:
                self._acquiring = False
                try:
                    cam.EndAcquisition()
                except Exception:
                    logger.debug("Spinnaker EndAcquisition failed", exc_info=True)
            try:
                if cam.IsInitialized():
                    cam.DeInit()
            except Exception:
                logger.debug("Spinnaker DeInit failed", exc_info=True)
            del cam
        if self._on_release is not None:
            self._on_release()

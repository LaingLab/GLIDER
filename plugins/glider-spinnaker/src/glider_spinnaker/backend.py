"""The ``glider.camera_backend`` entry point: Spinnaker cameras for CameraManager."""

from __future__ import annotations

import atexit
import logging
import threading

from glider_spinnaker.capture import SpinnakerCapture

logger = logging.getLogger(__name__)


def _import_pyspin():
    try:
        import PySpin
    except Exception as e:  # ImportError, or a DLL that fails to load
        logger.info(
            "PySpin is not installed (%s); Spinnaker cameras are unavailable. Install the "
            "spinnaker_python wheel for this Python from Teledyne's Spinnaker download page.",
            e,
        )
        return None
    return PySpin


class SpinnakerBackend:
    """Lists and opens the cameras the Spinnaker SDK sees, by serial number."""

    name = "spinnaker"

    def __init__(self, pyspin):
        self._ps = pyspin
        self._system = None
        self._lock = threading.Lock()

    def _get_system(self):
        # One System per process for its whole life: Spinnaker refuses to
        # release it while any camera reference is alive, and the capture loop
        # and the camera list hold them on different threads.
        with self._lock:
            if self._system is None:
                self._system = self._ps.System.GetInstance()
                atexit.register(self._shutdown)
            return self._system

    def _shutdown(self) -> None:
        with self._lock:
            system, self._system = self._system, None
        if system is not None:
            try:
                system.ReleaseInstance()
            except Exception:
                logger.debug("Spinnaker ReleaseInstance at exit failed", exc_info=True)

    @staticmethod
    def _tl_string(cam, name: str) -> str:
        try:
            node = getattr(cam.TLDevice, name)
            return str(node.GetValue())
        except Exception:
            return ""

    def enumerate(self):
        from glider.vision.camera_backends import BackendCamera

        cameras = []
        cam_list = self._get_system().GetCameras()
        try:
            for i in range(cam_list.GetSize()):
                cam = cam_list.GetByIndex(i)
                try:
                    serial = self._tl_string(cam, "DeviceSerialNumber")
                    model = self._tl_string(cam, "DeviceModelName") or "Spinnaker camera"
                finally:
                    del cam
                if not serial:
                    continue
                # Not initialised here: Init is slow and fails on a camera
                # another program holds. The size is read back when it opens.
                cameras.append(BackendCamera(device_id=serial, name=f"{model} ({serial})"))
        finally:
            cam_list.Clear()
        # Serial order, so the index GLIDER saves finds the same camera again.
        return sorted(cameras, key=lambda c: c.device_id)

    def open(self, device_id: str, settings):
        cam_list = self._get_system().GetCameras()
        try:
            cam = cam_list.GetBySerial(device_id)
            if cam is None or not cam.IsValid():
                logger.error("Spinnaker camera %s is not connected", device_id)
                return None
        finally:
            cam_list.Clear()
        capture = SpinnakerCapture(self._ps, cam, settings)
        del cam
        if not capture.isOpened():
            return None
        logger.info("Opened Spinnaker camera %s", device_id)
        return capture


def backend():
    """Entry-point factory: the backend, or None without PySpin."""
    pyspin = _import_pyspin()
    return None if pyspin is None else SpinnakerBackend(pyspin)

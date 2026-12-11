"""Camera backends from plugins: cameras OpenCV cannot open.

Machine-vision cameras (USB3 Vision, GigE Vision) are not UVC devices, so the
DirectShow / V4L2 probing in :class:`~glider.vision.camera_manager.CameraManager`
never sees them. A plugin adds them by declaring an entry point in the
``glider.camera_backend`` group whose target is a factory: called with no
arguments, it returns one :class:`CameraBackend` (or ``None`` when its SDK is
missing). For example, in the plugin's ``pyproject.toml``::

    [project.entry-points."glider.camera_backend"]
    spinnaker = "glider_spinnaker.backend:backend"

The rest of GLIDER addresses cameras by an integer index, so each plugin camera
gets one at or above :data:`PLUGIN_INDEX_BASE`: backends sorted by name take
slots of :data:`SLOT_SIZE` indices, and a backend's cameras are numbered in the
order it lists them (list them in a stable order, such as by serial number, so
a saved experiment reopens the same camera).

:meth:`CameraBackend.open` returns a capture shaped like ``cv2.VideoCapture``
(``isOpened``, ``grab``, ``retrieve``, ``read``, ``get``, ``set``, ``release``,
``getBackendName``), so the capture loop, preview, recording and multi-camera
paths use it unchanged. ``set`` returns False for a property the camera does
not have.

A backend that raises is logged and skipped; one plugin's bug must not take
camera selection down with it.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger(__name__)

ENTRY_POINT_GROUP = "glider.camera_backend"

#: Plugin cameras are numbered from here, clear of any OpenCV device index.
PLUGIN_INDEX_BASE = 1000
#: Indices per backend.
SLOT_SIZE = 100


@dataclass
class BackendCamera:
    """One camera a backend can open."""

    #: Stable identifier within the backend, such as the serial number.
    device_id: str
    #: What the camera list shows.
    name: str
    resolutions: list[tuple[int, int]] = field(default_factory=list)
    max_fps: float = 30.0


@runtime_checkable
class CameraBackend(Protocol):
    #: Short unique name, such as ``"spinnaker"``.
    name: str

    def enumerate(self) -> list[BackendCamera]: ...

    def open(self, device_id: str, settings: Any) -> Any:
        """Open one camera at ``settings`` (a ``CameraSettings``).

        Returns a ``cv2.VideoCapture``-shaped capture, or None if the camera
        could not be opened.
        """
        ...


_lock = threading.Lock()
_backends: list[CameraBackend] | None = None
#: index -> (backend, device_id), from the last enumeration of each backend.
_index_map: dict[int, tuple[CameraBackend, str]] = {}


def load_camera_backends(entry_points=None) -> list[CameraBackend]:
    """Every camera backend the installed plugins offer, sorted by name.

    Loaded once per process. ``entry_points`` replaces discovery (tests); it
    is an iterable of objects with ``name`` and ``load()``, and is not cached.
    """
    global _backends
    if entry_points is None:
        with _lock:
            if _backends is not None:
                return list(_backends)
        from importlib.metadata import entry_points as _eps

        found = _load(_eps(group=ENTRY_POINT_GROUP))
        with _lock:
            _backends = found
        return list(found)
    return _load(entry_points)


def _load(entry_points) -> list[CameraBackend]:
    backends: dict[str, CameraBackend] = {}
    for ep in sorted(entry_points, key=lambda e: e.name):
        try:
            made = ep.load()()
        except Exception:  # noqa: BLE001 - a broken plugin is skipped, not fatal
            logger.exception("camera backend plugin %r failed to load", ep.name)
            continue
        if made is None:
            logger.info("camera backend plugin %r is not available (SDK missing?)", ep.name)
            continue
        if not isinstance(made, CameraBackend):
            logger.warning("camera backend plugin %r gave an unusable backend %r", ep.name, made)
            continue
        if made.name in backends:
            logger.warning("camera backend %r is offered twice; keeping the first", made.name)
            continue
        backends[made.name] = made
    return sorted(backends.values(), key=lambda b: b.name)


def set_camera_backends(backends: list[CameraBackend] | None) -> None:
    """Replace the loaded backends (tests); ``None`` rediscovers them next time."""
    global _backends
    with _lock:
        _backends = None if backends is None else sorted(backends, key=lambda b: b.name)
        _index_map.clear()


def is_plugin_index(index: int) -> bool:
    return isinstance(index, int) and index >= PLUGIN_INDEX_BASE


def enumerate_plugin_cameras(skip_indices=()) -> list[tuple[int, BackendCamera]]:
    """``(index, camera)`` for every camera the plugin backends list.

    Indices in ``skip_indices`` (open elsewhere in this process) are left out
    of the result but keep their place in the numbering.
    """
    skip = set(skip_indices)
    found: list[tuple[int, BackendCamera]] = []
    for slot, backend in enumerate(load_camera_backends()):
        try:
            cameras = list(backend.enumerate())
        except Exception:  # noqa: BLE001
            logger.exception("camera backend %r failed to list its cameras", backend.name)
            continue
        if len(cameras) > SLOT_SIZE:
            logger.warning(
                "camera backend %r lists %d cameras; only the first %d are usable",
                backend.name,
                len(cameras),
                SLOT_SIZE,
            )
            cameras = cameras[:SLOT_SIZE]
        base = PLUGIN_INDEX_BASE + slot * SLOT_SIZE
        with _lock:
            for index in [i for i, (b, _) in _index_map.items() if b is backend]:
                del _index_map[index]
            for n, cam in enumerate(cameras):
                _index_map[base + n] = (backend, cam.device_id)
        found += [(base + n, cam) for n, cam in enumerate(cameras) if base + n not in skip]
    return found


def resolve_plugin_index(index: int) -> tuple[CameraBackend, str] | None:
    """The backend and device behind a plugin camera index, enumerating if needed.

    A saved experiment reopens by index before anything has listed cameras, so
    a miss triggers one enumeration.
    """
    with _lock:
        hit = _index_map.get(index)
    if hit is not None:
        return hit
    enumerate_plugin_cameras()
    with _lock:
        return _index_map.get(index)


def open_plugin_camera(index: int, settings: Any) -> Any:
    """Open the plugin camera at ``index``; None if there is none or it failed."""
    hit = resolve_plugin_index(index)
    if hit is None:
        logger.error("No plugin camera at index %d (unplugged, or its plugin is missing?)", index)
        return None
    backend, device_id = hit
    try:
        return backend.open(device_id, settings)
    except Exception:  # noqa: BLE001
        logger.exception("camera backend %r could not open %s", backend.name, device_id)
        return None

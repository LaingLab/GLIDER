"""
Computer Vision Processor - Real-time frame analysis.

Provides configurable CV processing including:
- Object detection (YOLO, background subtraction)
- Multi-object tracking with persistent IDs
- Motion detection
"""

import logging
import math
import os
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import Enum, auto
from itertools import pairwise
from typing import TYPE_CHECKING, Any

# Disable Ultralytics' runtime auto-installer BEFORE the package is imported
# anywhere in the process. By default, ``ultralytics.utils.checks.check_requirements``
# shells out to ``pip install <pkg>`` whenever a tracker dep (lap, lapx) is
# missing. In any environment where ``pip`` isn't on PATH — frozen builds,
# the Pi venv, sandboxed test runs — that produces a 4-second stall and a
# stack of noisy "non-zero exit status 127" warnings on every frame. We'd
# rather surface a clean ImportError and fall back to a working backend.
# Setting the env var here is sufficient: ultralytics reads it lazily on the
# first call into checks.py.
os.environ.setdefault("YOLO_AUTOINSTALL", "False")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial import distance as dist  # noqa: E402

if TYPE_CHECKING:
    from glider.vision.zones import ZoneConfiguration, ZoneState, ZoneTracker

logger = logging.getLogger(__name__)


def resolve_model_path(model_path: str) -> tuple[str, bool]:
    """Normalize a user-chosen model path and detect the NCNN format.

    Ultralytics loads an NCNN model from the *directory* that holds
    ``model.ncnn.param`` / ``model.ncnn.bin`` (exported as ``*_ncnn_model/``).
    Users may point either at that folder or at the ``.param`` file itself, so
    we normalize a ``.param`` selection to its parent directory.

    Args:
        model_path: Path the user selected (``.pt`` file, ``.param`` file, or
            an NCNN model directory).

    Returns:
        ``(resolved_path, is_ncnn)`` where ``resolved_path`` is the path to
        hand to ``ultralytics.YOLO`` and ``is_ncnn`` indicates the NCNN
        (CPU-only) backend.
    """
    path = os.path.normpath(model_path)

    # A directly-selected .param file → load its containing folder.
    if os.path.isfile(path) and path.lower().endswith(".param"):
        return os.path.dirname(path), True

    # A directory is NCNN if it looks like an export folder or contains params.
    if os.path.isdir(path):
        if path.lower().endswith("_ncnn_model") or os.path.isfile(
            os.path.join(path, "model.ncnn.param")
        ):
            return path, True

    return path, False


def keypoints_to_array(kp_obj: Any) -> np.ndarray:
    """Normalize an Ultralytics per-instance keypoints object to ``(K, C)``.

    Ultralytics exposes keypoints for one instance as ``(1, K, 2|3)``. We
    prefer ``.data`` (which includes the visibility/confidence column when the
    model provides it) and fall back to ``.xy``, then squeeze the leading
    instance dimension so both the dot renderer and the vision-cone code see a
    flat ``(K, 2)`` or ``(K, 3)`` array.
    """
    tensor = kp_obj.data if getattr(kp_obj, "data", None) is not None else kp_obj.xy
    arr = np.asarray(tensor.cpu().numpy())
    if arr.ndim == 3:
        arr = arr[0]
    return arr


def draw_keypoints_on(
    frame: np.ndarray,
    tracked: list[Any],
    *,
    color: tuple[int, int, int],
    radius: int,
    min_confidence: float,
) -> None:
    """Draw each tracked object's pose keypoints as filled dots on ``frame``.

    Shared by the live overlay (``CVProcessor.draw_overlays``) and the batch
    video-tracking annotation so both render keypoints identically. Each
    object's ``keypoints`` is an ``Nx2`` (x, y) or ``Nx3`` (x, y, confidence)
    array (possibly with a leading instance dim). Keypoints with a confidence
    column below ``min_confidence`` are skipped, as are ``(0, 0)`` placeholders
    (which pose models emit for undetected keypoints) and out-of-frame points.
    """
    h, w = frame.shape[:2]
    for obj in tracked:
        kps = getattr(obj, "keypoints", None)
        if kps is None:
            continue
        kps = np.asarray(kps)
        if kps.ndim == 0 or kps.shape[-1] < 2:
            continue
        kps = kps.reshape(-1, kps.shape[-1])
        for kp in kps:
            if kps.shape[1] >= 3 and float(kp[2]) < min_confidence:
                continue
            x, y = int(round(float(kp[0]))), int(round(float(kp[1])))
            if (x <= 0 and y <= 0) or not (0 <= x < w and 0 <= y < h):
                continue
            cv2.circle(frame, (x, y), radius, color, -1)


def read_ncnn_metadata_task(ncnn_dir: str) -> str | None:
    """Read the ``task`` (e.g. ``"pose"``) from an NCNN export's metadata.yaml.

    Ultralytics writes ``task`` into ``metadata.yaml`` at export time but does
    NOT infer it when loading an NCNN directory — it warns and assumes
    ``detect``. For a pose model that misreads keypoint channels as class
    scores (a ``KeyError`` on the class name). We read the task here so the
    caller can pass it explicitly to ``YOLO(path, task=...)``.

    Returns the task string, or ``None`` if the file or key is absent (in
    which case Ultralytics falls back to its own guess).
    """
    meta = os.path.join(ncnn_dir, "metadata.yaml")
    if not os.path.isfile(meta):
        return None
    try:
        import yaml

        with open(meta) as f:
            data = yaml.safe_load(f) or {}
        task = data.get("task")
        return str(task) if task else None
    except Exception:
        logger.warning("Could not read task from %s", meta, exc_info=True)
        return None


def _resolve_device_for_yolo() -> str:
    """Resolve the best torch device for YOLO, defaulting to CPU on failure.

    Wrapped in its own function (rather than inlined) so the import cost of
    ``torch`` is only paid when a ``.pt`` model actually loads, and so tests
    can stub device selection deterministically.
    """
    from glider.vision.pose.device import resolve_device

    return resolve_device(None)


IDENTITY_MODES = ("off", "appearance", "continuity")


def identity_unsupported_reason(backend: "DetectionBackend") -> str | None:
    """Why *backend* cannot name animals, or None for the YOLO backends."""
    if backend in (DetectionBackend.YOLO_V8, DetectionBackend.YOLO_BYTETRACK):
        return None
    return f"Identity needs a YOLO model; the active backend is {backend.name}."


class DetectionBackend(Enum):
    """Available detection backends."""

    BACKGROUND_SUBTRACTION = auto()  # Fast, no model required
    YOLO_V8 = auto()  # Requires ultralytics (detection only)
    YOLO_BYTETRACK = auto()  # YOLO + ByteTrack multi-object tracking
    MOTION_ONLY = auto()  # Just motion detection
    POSE_MODEL = auto()  # SLEAP / DeepLabCut single-instance keypoints


# Backends that load weights from ``CVSettings.model_path``. Changing the path
# on one of these has to force a reload; the others ignore it entirely.
_MODEL_BACKED_BACKENDS = frozenset(
    {DetectionBackend.YOLO_V8, DetectionBackend.YOLO_BYTETRACK, DetectionBackend.POSE_MODEL}
)

# Padding added around the extent of a pose model's confident keypoints, as a
# fraction of the box's larger side. A box that hugs the keypoints exactly
# would have zero area for an animal seen head-on or tail-on.
POSE_BBOX_MARGIN = 0.10
# Floor for that padding, in pixels, so a tight cluster of keypoints (e.g. two
# adjacent points) still gets a usable box instead of one a few pixels wide.
POSE_BBOX_MIN_MARGIN_PX = 4.0


def parse_keypoint_names(text: str) -> list[str]:
    """Parse a comma-separated bodypart-name list into ``CVSettings`` form.

    Blank entries are dropped and surrounding whitespace stripped, so
    ``"nose, left_ear,, right_ear "`` yields three names. Order is
    significant — it must match the model's keypoint output order.
    """
    return [part.strip() for part in text.split(",") if part.strip()]


@dataclass(frozen=True)
class BackendDegradation:
    """Record of the running backend differing from the configured one.

    Produced when a requested backend can't be brought up — ultralytics
    absent, weights missing, ``lap`` not installed — and the processor falls
    back to something it can run. This is *runtime* state: it never changes
    ``CVSettings``, so the operator's choice survives a save and reappears on
    a machine that can honour it.
    """

    requested: DetectionBackend
    active: DetectionBackend
    reason: str

    def __str__(self) -> str:
        return (
            f"{self.requested.name} unavailable — running {self.active.name} "
            f"instead ({self.reason})"
        )


@dataclass
class Detection:
    """Single detection result."""

    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[int, int, int, int]  # x, y, w, h
    centroid: tuple[int, int] = field(default=(0, 0))
    track_id: int | None = None  # ByteTrack assigned ID

    def __post_init__(self):
        # Calculate centroid from bbox
        x, y, w, h = self.bbox
        self.centroid = (x + w // 2, y + h // 2)


@dataclass
class TrackedObject:
    """Tracked object with persistent ID."""

    track_id: int
    class_name: str
    bbox: tuple[int, int, int, int]
    confidence: float
    centroid: tuple[int, int]
    age: int = 0  # Frames since first seen
    disappeared: int = 0  # Frames since last seen
    velocity: float = 0.0  # Current velocity in pixels/frame
    keypoints: np.ndarray | None = None  # Nx2 or Nx3 array of keypoint coords
    animal: str | None = None  # identity name; None = unnamed
    visible: bool = True  # False = named animal hidden, held at last seen spot
    identity_flag: str = ""  # "close+stitched+gap+relabeled" subset; "" = certain

    def to_dict(self) -> dict[str, Any]:
        result = {
            "track_id": self.track_id,
            "class_name": self.class_name,
            "bbox": self.bbox,
            "confidence": self.confidence,
            "centroid": self.centroid,
            "age": self.age,
            "velocity": self.velocity,
            "animal": self.animal,
            "visible": self.visible,
            "identity_flag": self.identity_flag,
        }
        if self.keypoints is not None:
            result["keypoints"] = self.keypoints.tolist()
        return result


@dataclass
class MotionResult:
    """Motion detection result."""

    motion_detected: bool
    motion_area: float  # Percentage of frame with motion (0.0 to 1.0)
    motion_contours: list[np.ndarray] = field(default_factory=list)
    motion_mask: np.ndarray | None = None


@dataclass
class CVSettings:
    """Computer vision processing settings."""

    enabled: bool = True
    backend: DetectionBackend = DetectionBackend.BACKGROUND_SUBTRACTION
    model_path: str | None = None  # For YOLO
    confidence_threshold: float = 0.5
    min_detection_area: int = 500  # Minimum contour area for detection
    motion_threshold: float = 25.0  # Threshold for motion detection
    motion_area_threshold: float = 0.01  # 1% of frame for motion trigger
    tracking_enabled: bool = True
    max_disappeared: int = 50  # Frames before dropping track
    # Keep only the most confident detection per frame, so exactly one animal
    # is tracked, logged and drawn. Off by default: multi-animal rigs (pup
    # retrieval, dyads) rely on every detection being tracked, and files saved
    # before this setting existed must keep behaving as they did.
    single_animal: bool = False
    draw_overlays: bool = True
    overlay_color: tuple[int, int, int] = (0, 255, 0)  # BGR green
    overlay_thickness: int = 2
    show_labels: bool = True
    show_trails: bool = False
    # Keypoint (pose) rendering
    show_keypoints: bool = True
    keypoint_radius: int = 3
    keypoint_color: tuple[int, int, int] = (0, 0, 255)  # BGR red
    keypoint_min_confidence: float = 0.3  # Skip keypoints below this confidence
    # Bodypart names in model output order, used to label rows in the
    # keypoints CSV. Pose weights don't carry bodypart names (Ultralytics
    # `names` is the *class* map, not the keypoint map), so this is
    # operator-supplied. When empty — or shorter than the model's keypoint
    # count — the logger falls back to the positional index.
    keypoint_names: list[str] = field(default_factory=list)
    process_every_n_frames: int = 1  # Process CV every N frames (1 = every frame)
    smoothing_window: int = 5  # Frames for velocity smoothing
    # Vision cone settings
    vision_cone_enabled: bool = False
    vision_cone_fov: float = 120.0  # Total field of view in degrees
    vision_cone_color: tuple[int, int, int] = (0, 255, 255)  # BGR yellow
    vision_cone_alpha: float = 0.3  # Overlay transparency
    # Live multi-animal identity. "off" keeps tracks anonymous, as before.
    identity_mode: str = "off"
    # Each {"name": str, "class_name": str | None}; class_name is the model
    # class that marks this animal in "appearance" mode.
    animals: list[dict[str, str | None]] = field(default_factory=list)
    identity_separation_px: float = 60.0
    identity_relabel_s: float = 0.5
    identity_max_travel_px: float = 40.0

    def copy(self) -> "CVSettings":
        """Return an independent copy, safe to hand to a mutating consumer.

        ``dataclasses.replace`` alone is not enough: every other field is an
        immutable scalar or tuple, but ``keypoint_names`` is a list, and a
        shallow copy would share it. Callers that hand these settings to
        something that edits them — the camera settings dialog edits in place —
        must copy first, or the edit lands on the live object and
        ``update_settings`` can no longer tell what changed.
        """
        return replace(
            self,
            keypoint_names=list(self.keypoint_names),
            animals=[dict(a) for a in self.animals],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "backend": self.backend.name,
            "model_path": self.model_path,
            "confidence_threshold": self.confidence_threshold,
            "min_detection_area": self.min_detection_area,
            "motion_threshold": self.motion_threshold,
            "motion_area_threshold": self.motion_area_threshold,
            "tracking_enabled": self.tracking_enabled,
            "max_disappeared": self.max_disappeared,
            "single_animal": self.single_animal,
            "draw_overlays": self.draw_overlays,
            "overlay_color": self.overlay_color,
            "overlay_thickness": self.overlay_thickness,
            "show_labels": self.show_labels,
            "show_trails": self.show_trails,
            "show_keypoints": self.show_keypoints,
            "keypoint_radius": self.keypoint_radius,
            "keypoint_color": self.keypoint_color,
            "keypoint_min_confidence": self.keypoint_min_confidence,
            "keypoint_names": list(self.keypoint_names),
            "process_every_n_frames": self.process_every_n_frames,
            "smoothing_window": self.smoothing_window,
            "vision_cone_enabled": self.vision_cone_enabled,
            "vision_cone_fov": self.vision_cone_fov,
            "vision_cone_color": self.vision_cone_color,
            "vision_cone_alpha": self.vision_cone_alpha,
            "identity_mode": self.identity_mode,
            "animals": [dict(a) for a in self.animals],
            "identity_separation_px": self.identity_separation_px,
            "identity_relabel_s": self.identity_relabel_s,
            "identity_max_travel_px": self.identity_max_travel_px,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CVSettings":
        backend_name = data.get("backend", "BACKGROUND_SUBTRACTION")
        backend = (
            DetectionBackend[backend_name]
            if isinstance(backend_name, str)
            else DetectionBackend.BACKGROUND_SUBTRACTION
        )

        return cls(
            enabled=data.get("enabled", True),
            backend=backend,
            model_path=data.get("model_path"),
            confidence_threshold=data.get("confidence_threshold", 0.5),
            min_detection_area=data.get("min_detection_area", 500),
            motion_threshold=data.get("motion_threshold", 25.0),
            motion_area_threshold=data.get("motion_area_threshold", 0.01),
            tracking_enabled=data.get("tracking_enabled", True),
            max_disappeared=data.get("max_disappeared", 50),
            single_animal=bool(data.get("single_animal", False)),
            draw_overlays=data.get("draw_overlays", True),
            overlay_color=tuple(data.get("overlay_color", [0, 255, 0])),
            overlay_thickness=data.get("overlay_thickness", 2),
            show_labels=data.get("show_labels", True),
            show_trails=data.get("show_trails", False),
            show_keypoints=data.get("show_keypoints", True),
            keypoint_radius=data.get("keypoint_radius", 3),
            keypoint_color=tuple(data.get("keypoint_color", [0, 0, 255])),
            keypoint_min_confidence=data.get("keypoint_min_confidence", 0.3),
            keypoint_names=[str(n) for n in data.get("keypoint_names", [])],
            process_every_n_frames=data.get("process_every_n_frames", 1),
            smoothing_window=data.get("smoothing_window", 5),
            vision_cone_enabled=data.get("vision_cone_enabled", False),
            vision_cone_fov=data.get("vision_cone_fov", 120.0),
            vision_cone_color=tuple(data.get("vision_cone_color", [0, 255, 255])),
            vision_cone_alpha=data.get("vision_cone_alpha", 0.3),
            identity_mode=(
                data["identity_mode"] if data.get("identity_mode") in IDENTITY_MODES else "off"
            ),
            # An animal with no name can't be referenced or exported: drop it.
            animals=[
                dict(a)
                for a in data.get("animals", [])
                if isinstance(a, dict) and str(a.get("name") or "").strip()
            ],
            identity_separation_px=data.get("identity_separation_px", 60.0),
            identity_relabel_s=data.get("identity_relabel_s", 0.5),
            identity_max_travel_px=data.get("identity_max_travel_px", 40.0),
        )


# The track ID the single animal is reported under when ByteTrack is running.
# ByteTrack mints a new ID every time it loses and re-acquires a target, and in
# single-animal mode the most confident box can hop between its tracks from one
# frame to the next; either would split one animal's trajectory across several
# IDs in the log. 1 is ByteTrack's own first ID, so a clean single-animal run
# reads the same with or without the pin.
SINGLE_ANIMAL_TRACK_ID = 1


def _identity_key(s: CVSettings) -> tuple:
    """Every setting the identity assigner is built from, copied."""
    return (
        s.identity_mode,
        [dict(a) for a in s.animals],
        s.identity_separation_px,
        s.identity_relabel_s,
        s.identity_max_travel_px,
    )


def keep_most_confident(detections: list[Detection]) -> list[Detection]:
    """Reduce a frame's detections to the single most confident one.

    Used when ``CVSettings.single_animal`` is on. A filter on detections
    rather than ``max_det=1`` on the model: ByteTrack needs every candidate to
    keep its tracks alive, and background subtraction has no such knob. Ties
    keep the earliest detection, so the choice is deterministic for a given
    model output. Detections carry their keypoints, so pose results are
    filtered by the same rule.
    """
    if len(detections) <= 1:
        return list(detections)
    return [max(detections, key=lambda d: d.confidence)]


class ObjectTracker:
    """
    Simple centroid-based multi-object tracker.

    Assigns persistent IDs to detected objects across frames
    using centroid distance matching.
    """

    def __init__(self, max_disappeared: int = 50):
        """
        Initialize the tracker.

        Args:
            max_disappeared: Maximum frames before dropping a track
        """
        self._next_id = 0
        self._objects: OrderedDict[int, TrackedObject] = OrderedDict()
        self._max_disappeared = max_disappeared

    def reset(self) -> None:
        """Reset the tracker, clearing all tracks."""
        self._next_id = 0
        self._objects.clear()

    def _register(self, detection: Detection) -> int:
        """Register a new object."""
        track_id = self._next_id
        self._objects[track_id] = TrackedObject(
            track_id=track_id,
            class_name=detection.class_name,
            bbox=detection.bbox,
            confidence=detection.confidence,
            centroid=detection.centroid,
            age=0,
            disappeared=0,
            keypoints=getattr(detection, "_keypoints", None),
        )
        self._next_id += 1
        return track_id

    def _deregister(self, track_id: int) -> None:
        """Deregister an object."""
        del self._objects[track_id]

    def update(self, detections: list[Detection]) -> list[TrackedObject]:
        """
        Update tracker with new detections.

        Args:
            detections: List of detections from current frame

        Returns:
            List of currently tracked objects
        """
        # If no detections, mark all objects as disappeared
        if len(detections) == 0:
            for track_id in list(self._objects.keys()):
                self._objects[track_id].disappeared += 1
                if self._objects[track_id].disappeared > self._max_disappeared:
                    self._deregister(track_id)
            return self._visible()

        # If no existing objects, register all detections
        if len(self._objects) == 0:
            for detection in detections:
                self._register(detection)
            return self._visible()

        # Get current object IDs and centroids
        object_ids = list(self._objects.keys())
        object_centroids = [self._objects[oid].centroid for oid in object_ids]

        # Get detection centroids
        input_centroids = [d.centroid for d in detections]

        # Compute distance matrix
        distance_matrix = dist.cdist(np.array(object_centroids), np.array(input_centroids))

        # Find minimum distance assignments
        rows = distance_matrix.min(axis=1).argsort()
        cols = distance_matrix.argmin(axis=1)[rows]

        used_rows = set()
        used_cols = set()

        for row, col in zip(rows, cols, strict=False):
            if row in used_rows or col in used_cols:
                continue

            # Update existing object with new detection
            track_id = object_ids[row]
            detection = detections[col]

            self._objects[track_id].centroid = detection.centroid
            self._objects[track_id].bbox = detection.bbox
            self._objects[track_id].confidence = detection.confidence
            self._objects[track_id].class_name = detection.class_name
            self._objects[track_id].disappeared = 0
            self._objects[track_id].age += 1
            self._objects[track_id].keypoints = getattr(detection, "_keypoints", None)

            used_rows.add(row)
            used_cols.add(col)

        # Handle unmatched existing objects (disappeared)
        unused_rows = set(range(distance_matrix.shape[0])) - used_rows
        for row in unused_rows:
            track_id = object_ids[row]
            self._objects[track_id].disappeared += 1
            if self._objects[track_id].disappeared > self._max_disappeared:
                self._deregister(track_id)

        # Handle unmatched detections (new objects)
        unused_cols = set(range(distance_matrix.shape[1])) - used_cols
        for col in unused_cols:
            self._register(detections[col])

        return self._visible()

    def _visible(self) -> list[TrackedObject]:
        """Tracks matched on this frame.

        Unmatched tracks are kept (up to ``max_disappeared``) so the ID
        survives a brief occlusion, but they are not reported: their bbox is
        where the animal *was*, and logging it as live froze the position,
        zeroed velocity and kept the animal in its last zone.

        Copies: the caller hands these to the GUI thread to log, while the CV
        thread may already be updating the tracker's own objects for the next
        frame, which put frame N+1's position in frame N's row.
        """
        return [replace(obj) for obj in self._objects.values() if obj.disappeared == 0]


class CVProcessor:
    """
    Real-time computer vision processor.

    Provides configurable CV processing including:
    - Object detection (bounding boxes)
    - Multi-object tracking with persistent IDs
    - Motion detection

    Can be toggled on/off for performance.
    """

    def __init__(self, settings: CVSettings | None = None):
        """
        Initialize the CV processor.

        Args:
            settings: CV settings, or None for defaults
        """
        self._settings = settings or CVSettings()
        # ``_settings`` is CONFIGURATION and is never written to from inside
        # this class — it is what the operator chose and what gets persisted.
        # ``_active_backend`` is RUNTIME state: the backend actually running,
        # which ``initialize()`` may downgrade when the requested one can't be
        # brought up. Every dispatch decision reads ``_active_backend``; only
        # serialization and the settings dialog read ``_settings.backend``.
        #
        # These were previously the same field, so a failed model load rewrote
        # the operator's choice in place. That silently destroyed it: a Pi
        # without ultralytics would open a YOLO experiment, degrade to
        # background subtraction, and write the degradation back on the next
        # save — for every machine downstream.
        self._active_backend: DetectionBackend = self._settings.backend
        self._degradation: BackendDegradation | None = None
        self._degradation_callbacks: list[Callable[[BackendDegradation], None]] = []
        self._bg_subtractor: cv2.BackgroundSubtractor | None = None
        self._yolo_model = None
        self._pose_backend = None
        # Resolved to the best available accelerator when a YOLO model loads;
        # stays "cpu" until then and if no GPU is present.
        self._device: str = "cpu"
        self._tracker: ObjectTracker | None = None
        self._identity: Any = None  # IdentityAssigner, built lazily when identity is on
        self._identity_key: tuple | None = None  # settings the assigner was built from
        #: The source's frame rate, set by whoever feeds frames (camera, video
        #: runner). Identity turns timestamp gaps into frame counts with it.
        self._frame_rate: float | None = None
        #: Per-animal live behaviour classifier (AnimalBehaviorClassifiers).
        self._animal_classifier: Any = None
        self._animal_behavior_callbacks: list[Callable[[Any], None]] = []
        self._initialized = False
        self._lock = threading.Lock()

        # Results callbacks
        self._detection_callbacks: list[Callable] = []
        self._tracking_callbacks: list[Callable] = []
        self._motion_callbacks: list[Callable] = []

        # Trail history for visualization
        self._trail_history: dict[int, list[tuple[int, int]]] = {}
        self._max_trail_length = 30

        # ByteTrack age tracking (since ByteTrack doesn't expose this)
        self._bytetrack_ages: dict[int, int] = {}

        # Frame skipping state
        self._frame_counter = 0
        self._last_detections: list[Detection] = []
        self._last_tracked: list[TrackedObject] = []
        self._last_motion: MotionResult = MotionResult(False, 0.0)
        #: True when the last process_frame returned the cached results above
        #: for a frame skipped by ``process_every_n_frames``.
        self.last_result_cached = False

        # Zone tracking
        self._zone_tracker: ZoneTracker | None = None
        self._zone_config: ZoneConfiguration | None = None
        self._zone_callbacks: list[Callable[[dict[str, ZoneState]], None]] = []

    @property
    def settings(self) -> CVSettings:
        """The operator's CV configuration. Safe to persist and to display.

        ``settings.backend`` is always what was *asked for*, never what a
        failed load left us running — see :attr:`active_backend`.
        """
        return self._settings

    @property
    def active_backend(self) -> DetectionBackend:
        """The backend actually running.

        Equals ``settings.backend`` unless a degradation occurred; see
        :attr:`degradation`. Read this to describe current behaviour, never to
        decide what to save or what to show pre-selected in a settings dialog.
        """
        return self._active_backend

    @property
    def degradation(self) -> BackendDegradation | None:
        """Why the running backend differs from the configured one, if it does.

        None when the configured backend is running normally. Reset on every
        :meth:`initialize`.
        """
        return self._degradation

    def on_backend_degraded(self, callback: Callable[[BackendDegradation], None]) -> None:
        """Register a callback fired when a backend can't be brought up.

        The fallback is otherwise only a log line, and an operator running a
        behavioural experiment should not have to read logs to discover their
        tracking model never loaded.

        Fired from :meth:`initialize` after ``self._lock`` is released, so a
        callback may safely re-enter the processor (e.g. read
        :attr:`active_backend`).

        .. warning::
           **Not guaranteed to fire on the GUI thread.** ``process_frame``
           initializes lazily if it hasn't been already, and runs on
           ``CVWorker``'s ``QThread`` — so this can arrive on a worker thread.
           A Qt listener must hop to the main thread (emit a signal with the
           default ``AutoConnection``) rather than touching widgets directly.
        """
        self._degradation_callbacks.append(callback)

    def _notify_degradation(self) -> None:
        """Fire degradation callbacks. Must be called outside ``self._lock``."""
        if self._degradation is None:
            return
        for cb in self._degradation_callbacks:
            try:
                cb(self._degradation)
            except Exception:
                logger.exception("Backend degradation callback raised")

    @property
    def is_initialized(self) -> bool:
        """Whether CV processor is initialized."""
        return self._initialized

    @property
    def identity_unavailable_reason(self) -> str | None:
        """Why identity cannot run, or None (off, or the backend supports it)."""
        if self._settings.identity_mode == "off":
            return None
        return identity_unsupported_reason(self._active_backend)

    @property
    def class_names(self) -> list[str]:
        """The loaded YOLO model's class names, in class-id order ([] if none)."""
        names = getattr(self._yolo_model, "names", None) or {}
        return [str(n) for n in (names.values() if isinstance(names, dict) else names)]

    @property
    def identity_active(self) -> bool:
        return self._settings.identity_mode != "off" and self.identity_unavailable_reason is None

    @property
    def identity_ready(self) -> bool:
        return self._identity is not None and self._identity.ready

    @property
    def needs_every_frame(self) -> bool:
        return self.identity_active and self._animal_classifier is not None

    def set_animal_classifiers(self, obj: Any) -> None:
        """Attach (or with None, detach) per-animal live behaviour classifiers."""
        self._animal_classifier = obj

    def on_animal_behavior(self, callback: Callable[[Any], None]) -> None:
        """Register a callback for each per-animal ``BehaviorEvent``.

        Fired from :meth:`process_frame`, i.e. on the CVWorker thread.
        """
        self._animal_behavior_callbacks.append(callback)

    def _get_identity(self):
        if self._identity is None:
            from glider.vision.identity_live import IdentityAssigner

            s = self._settings
            # A snapshot: the dialog may edit the live settings' animals in place.
            self._identity_key = _identity_key(s)
            fps = self.frame_rate
            if self._frame_rate is None:
                logger.warning(
                    "identity: no frame rate set for this source; assuming %g fps "
                    "(relabel delays and gap counts are wrong at any other rate)",
                    fps,
                )
            self._identity = IdentityAssigner(
                [a["name"] for a in s.animals],
                mode=s.identity_mode,
                class_names=[a.get("class_name") for a in s.animals],
                max_travel_px=s.identity_max_travel_px,
                separation_px=s.identity_separation_px,
                relabel_frames=round(s.identity_relabel_s * fps),
                fps=fps,
            )
        return self._identity

    @property
    def frame_rate(self) -> float:
        """The source's frame rate, or the 30 fps stand-in when none was set."""
        from glider.analysis.frame_rate import ASSUMED_FPS

        return self._frame_rate or ASSUMED_FPS

    @property
    def frame_rate_assumed(self) -> bool:
        """True while :attr:`frame_rate` is the stand-in, not the source's own."""
        return self._frame_rate is None

    def set_frame_rate(self, fps: float | None) -> None:
        """Tell the processor the rate of the frames it is fed.

        Identity counts frames between timestamps at this rate and turns its
        relabel delay (in seconds) into frames with it, so a 60 fps camera
        under a 30 fps assumption relabels in half the time it was set to. An
        assigner already built is updated in place: who is who is kept.
        """
        rate = float(fps) if fps and fps > 0 else None
        with self._lock:
            self._frame_rate = rate
            if self._identity is not None:
                self._identity.fps = self.frame_rate
                self._identity.relabel_frames = round(
                    self._settings.identity_relabel_s * self.frame_rate
                )

    def clear_identity(self) -> None:
        """Forget who is who (the next trial names its animals afresh).

        The identity assigner and any per-animal classifiers' history; trails,
        ByteTrack and zones are untouched.
        """
        with self._lock:
            self._identity = None
            if self._animal_classifier is not None:
                self._animal_classifier.reset()

    def seed_identity(
        self,
        placements: dict[str, tuple[float, float]],
        anonymous: list[tuple[float, float]],
    ) -> list[str]:
        """Bind clicks to the last frame's detections; returns unbound names."""
        with self._lock:
            return self._get_identity().seed(self._last_detections, placements, anonymous)

    def set_zone_configuration(self, config: "ZoneConfiguration") -> None:
        """
        Set zone configuration for zone tracking.

        Args:
            config: ZoneConfiguration instance
        """
        from glider.vision.zones import ZoneTracker

        # Under the lock: process_frame updates the zone tracker on the CV
        # thread, and rebuilding its states mid-update raised KeyError and
        # threw that frame's tracking away.
        with self._lock:
            self._zone_config = config
            if config and config.zones:
                if self._zone_tracker is None:
                    self._zone_tracker = ZoneTracker()
                self._zone_tracker.set_zone_configuration(config)
            else:
                self._zone_tracker = None
        if config and config.zones:
            logger.info(f"Set zone configuration with {len(config.zones)} zones")

    def get_zone_states(self) -> dict[str, "ZoneState"]:
        """
        Get current zone states.

        Returns:
            Dictionary of zone_id -> ZoneState
        """
        if self._zone_tracker:
            return self._zone_tracker.get_zone_states()
        return {}

    def on_zone_update(self, callback: Callable[[dict[str, "ZoneState"]], None]) -> None:
        """Register callback for zone state updates."""
        self._zone_callbacks.append(callback)

    def initialize(self) -> bool:
        """
        Initialize CV backends based on settings.

        Returns:
            True if initialization successful
        """
        try:
            with self._lock:
                # Start from the configured backend; _load_yolo_model may
                # downgrade the *active* one below. Cleared first so a previous
                # run's degradation doesn't outlive the condition that caused it.
                self._degradation = None
                self._active_backend = self._settings.backend

                # Initialize background subtractor
                if self._active_backend in (
                    DetectionBackend.BACKGROUND_SUBTRACTION,
                    DetectionBackend.MOTION_ONLY,
                ):
                    self._bg_subtractor = cv2.createBackgroundSubtractorMOG2(
                        history=500,
                        varThreshold=self._settings.motion_threshold,
                        detectShadows=True,
                    )
                    logger.info("Initialized background subtractor")

                # Initialize YOLO if selected
                elif self._active_backend in (
                    DetectionBackend.YOLO_V8,
                    DetectionBackend.YOLO_BYTETRACK,
                ):
                    self._load_yolo_model()

                # Initialize the pose-model backend if selected
                elif self._active_backend == DetectionBackend.POSE_MODEL:
                    self._load_pose_model()

                # Initialize tracker
                if self._settings.tracking_enabled:
                    self._tracker = ObjectTracker(max_disappeared=self._settings.max_disappeared)
                    logger.info("Initialized object tracker")

                self._initialized = True

        except Exception as e:
            # Every other backend degrades to something it can run (see
            # _load_yolo_model) and reports False here; a pose backend does
            # not get that treatment. Silently falling back to a different
            # algorithm is exactly the bug this backend exists to fix, so the
            # operator gets the model's own error instead.
            if self._active_backend == DetectionBackend.POSE_MODEL:
                raise
            logger.error(f"CV initialization failed: {e}")
            return False

        # Outside the lock: a listener reacting to this (e.g. reading
        # active_backend to update a status bar) must not deadlock on it.
        self._notify_degradation()
        return True

    def _load_yolo_model(self) -> None:
        """Load YOLO model for detection.

        If the user picked the YOLO_BYTETRACK backend, we additionally probe
        for ``lap`` (the linear-assignment library ByteTrack depends on) and
        downgrade to plain YOLO_V8 detection if it's missing. Without this
        check, ``model.track(...)`` would raise ``ModuleNotFoundError: No
        module named 'lap'`` on *every* frame and Ultralytics would shell out
        to ``pip install`` each time — see the ``YOLO_AUTOINSTALL`` note at
        the top of this file.
        """
        try:
            from ultralytics import YOLO

            raw_path = self._settings.model_path or "yolov8n.pt"
            model_path, is_ncnn = resolve_model_path(raw_path)

            if is_ncnn:
                # Ultralytics can't infer the task for an NCNN directory (it
                # warns and assumes 'detect'), which makes a pose model misread
                # its keypoint channels as class scores. Pass the task from the
                # export's metadata.yaml so pose models produce keypoints.
                task = read_ncnn_metadata_task(model_path)
                self._yolo_model = YOLO(model_path, task=task)
                # NCNN is a CPU-only backend; it has no torch device and calling
                # .to() on it raises. Pin to CPU and skip the accelerator move.
                self._device = "cpu"
                logger.info(f"Loaded NCNN model: {model_path} (task={task}, device=cpu)")
            else:
                self._yolo_model = YOLO(model_path)
                # Pin inference to the best available accelerator (CUDA > MPS >
                # CPU) so live detection uses the GPU instead of ultralytics'
                # CPU-leaning auto-pick, which never selects MPS on Apple
                # Silicon. Best-effort: if resolving or moving the model fails,
                # stay on CPU rather than break the live camera.
                try:
                    self._device = _resolve_device_for_yolo()
                    self._yolo_model.to(self._device)
                except Exception:
                    self._device = "cpu"
                    logger.warning("Could not select a GPU for YOLO; using CPU", exc_info=True)
                logger.info(f"Loaded YOLO model: {model_path} (device={self._device})")

            # ByteTrack-specific dependency probe.
            if self._active_backend == DetectionBackend.YOLO_BYTETRACK:
                import importlib.util

                if importlib.util.find_spec("lap") is None:
                    logger.warning(
                        "YOLO+ByteTrack selected but 'lap' is not installed; "
                        "falling back to YOLO detection only. Install lap to "
                        "enable persistent track IDs: pip install 'lap>=0.5.12'"
                    )
                    self._degrade_to(
                        DetectionBackend.YOLO_V8,
                        "'lap' is not installed, so ByteTrack cannot assign "
                        "persistent track IDs (pip install 'lap>=0.5.12')",
                    )
        except ImportError:
            logger.warning(
                "ultralytics not installed, falling back to background subtraction. "
                "Install with: pip install ultralytics"
            )
            self._degrade_to(
                DetectionBackend.BACKGROUND_SUBTRACTION,
                "ultralytics is not installed (pip install ultralytics)",
            )
            self._bg_subtractor = cv2.createBackgroundSubtractorMOG2(
                history=500, varThreshold=self._settings.motion_threshold, detectShadows=True
            )
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")
            self._degrade_to(
                DetectionBackend.BACKGROUND_SUBTRACTION,
                f"the model could not be loaded: {e}",
            )
            self._bg_subtractor = cv2.createBackgroundSubtractorMOG2()

    def _load_pose_model(self) -> None:
        """Load the configured SLEAP/DeepLabCut backend for detection.

        Unlike ``_load_yolo_model``, a failure here is not caught: the
        exception is left to propagate out of ``initialize()`` so the operator
        sees the model's own error rather than tracking quietly switching to
        background subtraction — the exact bug this backend exists to fix.
        """
        from glider.vision.pose.backend import load_pose_backend

        self._pose_backend = load_pose_backend(
            self._settings.model_path,
            conf_threshold=self._settings.keypoint_min_confidence,
        )
        logger.info(
            "Loaded pose model: %s (%d keypoints)",
            self._settings.model_path,
            len(self._pose_backend.keypoint_names),
        )

    def _degrade_to(self, backend: DetectionBackend, reason: str) -> None:
        """Fall back to ``backend`` at runtime, leaving configuration alone.

        Records against the *configured* backend rather than the current
        active one, so a two-step fallback (ByteTrack -> YOLO_V8 -> background
        subtraction) still reports what the operator originally asked for.
        """
        self._active_backend = backend
        self._degradation = BackendDegradation(
            requested=self._settings.backend,
            active=backend,
            reason=reason,
        )

    def process_frame(
        self, frame: np.ndarray, timestamp: float
    ) -> tuple[list[Detection], list[TrackedObject], MotionResult]:
        """
        Process a frame for detections, tracking, and motion.

        Args:
            frame: BGR image from camera
            timestamp: Frame timestamp

        Returns:
            Tuple of (detections, tracked_objects, motion_result)
        """
        self.last_result_cached = False
        if not self._settings.enabled:
            return [], [], MotionResult(False, 0.0)

        if not self._initialized:
            self.initialize()

        # Frame skipping for performance (identity needs every frame)
        identity = self.identity_active
        self._frame_counter += 1
        skip_n = self._settings.process_every_n_frames
        if not identity and skip_n > 1 and (self._frame_counter % skip_n) != 1:
            # Return cached results (but don't fire callbacks for skipped frames)
            self.last_result_cached = True
            return self._last_detections, self._last_tracked, self._last_motion

        with self._lock:
            # Apply background subtractor once per frame (it is stateful —
            # calling apply() twice corrupts the internal model).
            fg_mask = None
            if self._bg_subtractor is not None and self._active_backend in (
                DetectionBackend.BACKGROUND_SUBTRACTION,
                DetectionBackend.MOTION_ONLY,
            ):
                fg_mask = self._bg_subtractor.apply(frame)

            # Run detection
            # Identity does its own tracking: plain YOLO detections, no ByteTrack.
            detections = self._detect_yolo(frame) if identity else self._detect(frame, fg_mask)
            if self._settings.single_animal and not identity:
                detections = self._keep_single_animal(detections)

            # Run tracking
            tracked = []
            if self._settings.tracking_enabled:
                if identity:
                    tracked = self._get_identity().update(detections, timestamp)
                # ByteTrack provides its own tracking - convert detections to TrackedObjects
                elif self._active_backend == DetectionBackend.YOLO_BYTETRACK:
                    tracked = self._bytetrack_to_tracked(detections)
                elif self._tracker:
                    # Use centroid tracker for other backends
                    tracked = self._tracker.update(detections)

                # Update trail history
                self._update_trails(tracked)

                self._update_velocities(tracked)

            # Run motion detection (reuse fg_mask to avoid double-apply)
            motion = self._detect_motion(fg_mask)

            # Update zone tracking
            # Every processed frame, including ones with nothing tracked:
            # skipping those left a zone Occupied for good once the last
            # animal was lost, so On Exit never fired and a "stimulate while
            # in zone" flow kept stimulating.
            zone_states = {}
            if self._zone_tracker:
                h, w = frame.shape[:2]
                zone_states = self._zone_tracker.update(tracked, w, h)

            # Cache results for frame skipping
            self._last_detections = detections
            self._last_tracked = tracked
            self._last_motion = motion
            classifier = self._animal_classifier if identity else None

        if classifier is not None:
            try:
                events = classifier.push(tracked, timestamp, self._frame_counter)
            except Exception:
                logger.exception("Per-animal behaviour classification failed")
                events = []
            for event in events:
                for cb in self._animal_behavior_callbacks:
                    try:
                        cb(event)
                    except Exception as e:
                        logger.error(f"Animal behavior callback error: {e}")

        # Notify zone callbacks
        if zone_states:
            for cb in self._zone_callbacks:
                try:
                    cb(zone_states)
                except Exception as e:
                    logger.error(f"Zone callback error: {e}")

        # Notify callbacks
        for cb in self._detection_callbacks:
            try:
                cb(detections, timestamp)
            except Exception as e:
                logger.error(f"Detection callback error: {e}")

        for cb in self._tracking_callbacks:
            try:
                cb(tracked, timestamp)
            except Exception as e:
                logger.error(f"Tracking callback error: {e}")

        for cb in self._motion_callbacks:
            try:
                cb(motion, timestamp)
            except Exception as e:
                logger.error(f"Motion callback error: {e}")

        return detections, tracked, motion

    def _detect(self, frame: np.ndarray, fg_mask: np.ndarray | None = None) -> list[Detection]:
        """Run detection on frame.

        Dispatches on the *active* backend: if the configured one failed to
        load we must run what we actually brought up, not what was asked for.
        """
        if self._active_backend == DetectionBackend.YOLO_V8 and self._yolo_model:
            return self._detect_yolo(frame)
        elif self._active_backend == DetectionBackend.YOLO_BYTETRACK and self._yolo_model:
            return self._detect_yolo_bytetrack(frame)
        elif self._active_backend == DetectionBackend.POSE_MODEL and self._pose_backend is not None:
            return self._detect_pose(frame)
        elif self._active_backend == DetectionBackend.MOTION_ONLY:
            return []  # Motion-only mode, no object detection
        else:
            return self._detect_background_subtraction(frame, fg_mask)

    def _detect_yolo(self, frame: np.ndarray) -> list[Detection]:
        """YOLO-based detection."""
        if self._yolo_model is None:
            return []

        results = self._yolo_model(
            frame,
            conf=self._settings.confidence_threshold,
            device=self._device,
            verbose=False,
        )

        detections = []
        for r in results:
            # Extract per-detection keypoints if available (pose models)
            has_keypoints = r.keypoints is not None and len(r.keypoints) > 0
            for i, box in enumerate(r.boxes):
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                class_id = int(box.cls)
                det = Detection(
                    class_id=class_id,
                    class_name=r.names[class_id],
                    confidence=float(box.conf),
                    bbox=(int(x1), int(y1), int(x2 - x1), int(y2 - y1)),
                )
                if has_keypoints and i < len(r.keypoints):
                    det._keypoints = keypoints_to_array(r.keypoints[i])
                detections.append(det)
        return detections

    def _keep_single_animal(self, detections: list[Detection]) -> list[Detection]:
        """Apply single-animal mode to one frame's detections.

        Filtering happens before tracking, so the centroid tracker only ever
        sees one detection and keeps matching it to the same track. ByteTrack
        IDs are pinned to :data:`SINGLE_ANIMAL_TRACK_ID` for the reason given
        there. A box ByteTrack has not assigned an ID to is left without one,
        so ``_bytetrack_to_tracked`` drops it exactly as it would have before.
        """
        kept = keep_most_confident(detections)
        if self._active_backend == DetectionBackend.YOLO_BYTETRACK:
            for det in kept:
                if det.track_id is not None:
                    det.track_id = SINGLE_ANIMAL_TRACK_ID
        return kept

    def _bytetrack_to_tracked(self, detections: list[Detection]) -> list[TrackedObject]:
        """
        Convert ByteTrack detection results to TrackedObjects.

        ByteTrack assigns persistent IDs via the model.track() method,
        so we just need to convert the format.
        """
        tracked = []
        for det in detections:
            if det.track_id is not None:
                # Update age tracking for ByteTrack objects
                if det.track_id not in self._bytetrack_ages:
                    self._bytetrack_ages[det.track_id] = 0
                self._bytetrack_ages[det.track_id] += 1

                tracked.append(
                    TrackedObject(
                        track_id=det.track_id,
                        class_name=det.class_name,
                        bbox=det.bbox,
                        confidence=det.confidence,
                        centroid=det.centroid,
                        age=self._bytetrack_ages[det.track_id],
                        disappeared=0,
                        keypoints=getattr(det, "_keypoints", None),
                    )
                )
        return tracked

    def _detect_yolo_bytetrack(self, frame: np.ndarray) -> list[Detection]:
        """
        YOLO detection with ByteTrack multi-object tracking.

        Uses ultralytics built-in ByteTrack tracker for robust
        multi-object tracking with persistent IDs across frames.
        """
        if self._yolo_model is None:
            return []

        # Use model.track() for ByteTrack integration
        results = self._yolo_model.track(
            frame,
            conf=self._settings.confidence_threshold,
            persist=True,  # Persist tracks across frames
            tracker="bytetrack.yaml",  # Use ByteTrack
            device=self._device,
            verbose=False,
        )

        detections = []
        for r in results:
            if r.boxes is None:
                continue
            has_keypoints = r.keypoints is not None and len(r.keypoints) > 0
            for i, box in enumerate(r.boxes):
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                class_id = int(box.cls)

                # Get track ID if available (ByteTrack assigns these)
                track_id = None
                if box.id is not None:
                    track_id = int(box.id[0])

                detection = Detection(
                    class_id=class_id,
                    class_name=r.names[class_id],
                    confidence=float(box.conf),
                    bbox=(int(x1), int(y1), int(x2 - x1), int(y2 - y1)),
                    track_id=track_id,
                )
                if has_keypoints and i < len(r.keypoints):
                    detection._keypoints = keypoints_to_array(r.keypoints[i])
                detections.append(detection)

        return detections

    def _detect_pose(self, frame: np.ndarray) -> list[Detection]:
        """Pose-model detection: one detection per frame, when enough is seen.

        Mirrors the shape of the YOLO-pose branches above (see
        ``_detect_yolo``): a single ``Detection`` carries the full keypoint
        array as ``_keypoints``, so the tracker, the CSV writer and keypoint
        drawing pick it up exactly as they already do for YOLO-pose.
        """
        if self._pose_backend is None:
            return []

        xy, conf = self._pose_backend.predict(frame)
        xy = np.asarray(xy, dtype=np.float64)
        conf = np.asarray(conf, dtype=np.float64)

        confident = conf >= self._settings.keypoint_min_confidence
        if int(np.count_nonzero(confident)) < 2:
            # The same answer background subtraction gives when it finds
            # nothing; the tracker's disappeared-frame handling covers a
            # brief occlusion. One confident point has no extent to box.
            return []

        kept_xy = xy[confident]
        min_xy = kept_xy.min(axis=0)
        max_xy = kept_xy.max(axis=0)
        margin = max(float(np.max(max_xy - min_xy)) * POSE_BBOX_MARGIN, POSE_BBOX_MIN_MARGIN_PX)

        frame_h, frame_w = frame.shape[:2]
        x1 = max(0.0, float(min_xy[0]) - margin)
        y1 = max(0.0, float(min_xy[1]) - margin)
        x2 = min(float(frame_w), float(max_xy[0]) + margin)
        y2 = min(float(frame_h), float(max_xy[1]) + margin)

        det = Detection(
            class_id=0,
            class_name="animal",
            confidence=float(conf[confident].mean()),
            bbox=(int(x1), int(y1), int(x2 - x1), int(y2 - y1)),
        )
        # Every keypoint, not only the confident ones, so the CSV keeps the
        # model's own output; drawing already filters by keypoint_min_confidence.
        det._keypoints = np.concatenate([xy, conf[:, None]], axis=1)
        return [det]

    def _detect_background_subtraction(
        self, frame: np.ndarray, fg_mask: np.ndarray | None = None
    ) -> list[Detection]:
        """Background subtraction based detection."""
        if self._bg_subtractor is None:
            return []

        # Use pre-computed fg_mask if available (avoids double-apply)
        if fg_mask is None:
            fg_mask = self._bg_subtractor.apply(frame)

        # Threshold to remove shadows (shadows are gray, foreground is white)
        _, thresh = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)

        # Morphological operations to clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > self._settings.min_detection_area:
                x, y, w, h = cv2.boundingRect(contour)
                # Confidence based on contour area
                confidence = min(1.0, area / 10000)
                detections.append(
                    Detection(
                        class_id=0, class_name="object", confidence=confidence, bbox=(x, y, w, h)
                    )
                )

        return detections

    def _detect_motion(self, fg_mask: np.ndarray | None) -> MotionResult:
        """Detect motion in frame using pre-computed foreground mask."""
        if fg_mask is None:
            return MotionResult(False, 0.0)

        # Calculate motion area
        motion_pixels = np.sum(fg_mask > 200)
        total_pixels = fg_mask.size
        motion_area = motion_pixels / total_pixels

        # Find motion contours
        _, thresh = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        return MotionResult(
            motion_detected=motion_area > self._settings.motion_area_threshold,
            motion_area=motion_area,
            motion_contours=contours,
            motion_mask=fg_mask,
        )

    def _update_trails(self, tracked: list[TrackedObject]) -> None:
        """Update trail history for tracked objects."""
        current_ids = set()
        for obj in tracked:
            current_ids.add(obj.track_id)
            # A name just re-attached after a gap, or moved to another
            # detection, did not travel from its last point in one frame:
            # start its trail afresh, or the jump reads as a speed spike.
            flags = set(obj.identity_flag.split("+"))
            if obj.track_id not in self._trail_history or flags & {"stitched", "relabeled"}:
                self._trail_history[obj.track_id] = []
            self._trail_history[obj.track_id].append(obj.centroid)
            # Limit trail length
            if len(self._trail_history[obj.track_id]) > self._max_trail_length:
                self._trail_history[obj.track_id].pop(0)

        # Remove trails for objects no longer tracked
        for track_id in list(self._trail_history.keys()):
            if track_id not in current_ids:
                del self._trail_history[track_id]

    def _update_velocities(self, tracked: list[TrackedObject]) -> None:
        """Set each object's speed: mean step length over the last few trail points."""
        window = max(1, self._settings.smoothing_window)
        for obj in tracked:
            trail = self._trail_history.get(obj.track_id, [])[-(window + 1) :]
            steps = [math.dist(a, b) for a, b in pairwise(trail)]
            obj.velocity = sum(steps) / len(steps) if steps else 0.0

    def draw_overlays(
        self,
        frame: np.ndarray,
        detections: list[Detection],
        tracked: list[TrackedObject],
        motion: MotionResult | None = None,
    ) -> np.ndarray:
        """
        Draw detection/tracking overlays on frame.

        Args:
            frame: Input frame
            detections: Detection results
            tracked: Tracking results
            motion: Optional motion result

        Returns:
            Frame with overlays drawn
        """
        if not self._settings.draw_overlays:
            return frame

        output = frame.copy()
        color = self._settings.overlay_color
        thickness = self._settings.overlay_thickness

        # Draw tracked objects (preferred over raw detections)
        if tracked:
            for obj in tracked:
                x, y, w, h = obj.bbox
                # A hidden named animal is held at its last spot: drawn dimmed.
                shade = color if obj.visible else (128, 128, 128)
                cv2.rectangle(output, (x, y), (x + w, y + h), shade, thickness)
                if obj.animal:
                    cx, cy = (int(v) for v in obj.centroid)
                    cv2.putText(
                        output, obj.animal, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, shade, 2
                    )

                if self._settings.show_labels:
                    label = f"ID:{obj.track_id} {obj.class_name}"
                    label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    cv2.rectangle(
                        output, (x, y - label_size[1] - 10), (x + label_size[0], y), shade, -1
                    )
                    cv2.putText(
                        output, label, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1
                    )

                # Draw trail
                if self._settings.show_trails and obj.track_id in self._trail_history:
                    trail = self._trail_history[obj.track_id]
                    for i in range(1, len(trail)):
                        alpha = i / len(trail)
                        pt1 = trail[i - 1]
                        pt2 = trail[i]
                        cv2.line(output, pt1, pt2, color, max(1, int(thickness * alpha)))

        # Draw raw detections if no tracking
        elif detections:
            for det in detections:
                x, y, w, h = det.bbox
                cv2.rectangle(output, (x, y), (x + w, y + h), color, thickness)

                if self._settings.show_labels:
                    label = f"{det.class_name} {det.confidence:.2f}"
                    cv2.putText(
                        output, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, thickness
                    )

        # Draw pose keypoints as dots
        if tracked and self._settings.show_keypoints:
            self._draw_keypoints(output, tracked)

        # Draw vision cones based on keypoints
        if tracked and self._settings.vision_cone_enabled:
            self._draw_vision_cones(output, tracked)

        return output

    def _draw_keypoints(self, frame: np.ndarray, tracked: list[TrackedObject]) -> None:
        """Draw pose keypoints as filled dots on tracked objects.

        Each object's ``keypoints`` is an ``Nx2`` (x, y) or ``Nx3``
        (x, y, confidence) array. Keypoints with a confidence column are
        skipped below ``keypoint_min_confidence``. ``(0, 0)`` placeholders —
        which pose models emit for undetected keypoints — are skipped so we
        don't paint a dot in the frame corner.
        """
        draw_keypoints_on(
            frame,
            tracked,
            color=self._settings.keypoint_color,
            radius=self._settings.keypoint_radius,
            min_confidence=self._settings.keypoint_min_confidence,
        )

    def _draw_vision_cones(self, frame: np.ndarray, tracked: list[TrackedObject]) -> None:
        """
        Draw vision cones for tracked objects using keypoint-derived heading.

        Uses nose and ear keypoints (indices 0, 1, 2) from pose models to
        calculate head direction. Falls back to trail-based heading when
        keypoints are unavailable.

        Args:
            frame: Frame to draw on (modified in place)
            tracked: List of tracked objects
        """
        h, w = frame.shape[:2]
        cone_length = int(math.hypot(w, h))
        fov_half = math.radians(self._settings.vision_cone_fov / 2)
        color = self._settings.vision_cone_color
        alpha = self._settings.vision_cone_alpha

        overlay = frame.copy()

        for obj in tracked:
            heading = None
            origin_x, origin_y = None, None

            # Try keypoint-based heading (nose=0, left_ear=1, right_ear=2)
            if obj.keypoints is not None and len(obj.keypoints) >= 3:
                kp = obj.keypoints
                nose_x, nose_y = float(kp[0][0]), float(kp[0][1])
                l_ear_x, l_ear_y = float(kp[1][0]), float(kp[1][1])
                r_ear_x, r_ear_y = float(kp[2][0]), float(kp[2][1])

                # Only use if all keypoints are detected (non-zero)
                if nose_x > 0 and l_ear_x > 0 and r_ear_x > 0:
                    head_base_x = (l_ear_x + r_ear_x) / 2
                    head_base_y = (l_ear_y + r_ear_y) / 2
                    heading = math.atan2(nose_y - head_base_y, nose_x - head_base_x)
                    origin_x, origin_y = nose_x, nose_y

            # Fall back to trail-based heading
            if heading is None and obj.track_id in self._trail_history:
                trail = self._trail_history[obj.track_id]
                if len(trail) >= 2:
                    dx = trail[-1][0] - trail[-2][0]
                    dy = trail[-1][1] - trail[-2][1]
                    if abs(dx) > 1 or abs(dy) > 1:
                        heading = math.atan2(dy, dx)
                        origin_x = float(obj.centroid[0])
                        origin_y = float(obj.centroid[1])

            if heading is None:
                continue

            # Calculate cone triangle vertices
            left_x = int(origin_x + cone_length * math.cos(heading - fov_half))
            left_y = int(origin_y + cone_length * math.sin(heading - fov_half))
            right_x = int(origin_x + cone_length * math.cos(heading + fov_half))
            right_y = int(origin_y + cone_length * math.sin(heading + fov_half))

            triangle = np.array(
                [[int(origin_x), int(origin_y)], [left_x, left_y], [right_x, right_y]],
                dtype=np.int32,
            )

            cv2.fillPoly(overlay, [triangle], color)
            cv2.polylines(frame, [triangle], True, color, 1)

        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    def on_detection(self, callback: Callable[[list[Detection], float], None]) -> None:
        """Register callback for detection results."""
        self._detection_callbacks.append(callback)

    def on_tracking(self, callback: Callable[[list[TrackedObject], float], None]) -> None:
        """Register callback for tracking results."""
        self._tracking_callbacks.append(callback)

    def on_motion(self, callback: Callable[[MotionResult, float], None]) -> None:
        """Register callback for motion results."""
        self._motion_callbacks.append(callback)

    def update_settings(self, settings: CVSettings) -> None:
        """
        Update CV settings (may require reinitialization).

        Args:
            settings: New settings to apply
        """
        old_backend = self._settings.backend
        old_model_path = self._settings.model_path
        self._settings = settings
        if self._identity_key != _identity_key(settings):
            self._identity = None

        # Reinitialize if the backend changed, or if the model path changed on
        # a model-backed backend. Previously only a backend change triggered a
        # reload, so picking different weights in the settings dialog left the
        # *old* model running while the UI showed the new path — silently
        # attributing one model's detections to another.
        backend_changed = old_backend != settings.backend
        model_changed = (
            old_model_path != settings.model_path and settings.backend in _MODEL_BACKED_BACKENDS
        )
        if backend_changed or model_changed:
            self._initialized = False
            self.initialize()

        # Update tracker settings. initialize() only builds the tracker when
        # tracking is on, so turning it on later needs one built here.
        if settings.tracking_enabled and self._tracker is None:
            self._tracker = ObjectTracker(max_disappeared=settings.max_disappeared)
        if self._tracker:
            self._tracker._max_disappeared = settings.max_disappeared

    def reset(self, keep_identity: bool = False) -> None:
        """Reset the processor state.

        Args:
            keep_identity: Keep the animals' names. Run start resets with
                this set: the operator names the animals before pressing
                Start, and that naming must survive into the run.
        """
        # Under the lock: called from the GUI/flow thread while the CV worker
        # may be inside process_frame.
        with self._lock:
            if self._tracker:
                self._tracker.reset()
            self._trail_history.clear()
            self._bytetrack_ages.clear()
            if not keep_identity:
                self._identity = None
            # model.track(persist=True) keeps its ByteTrack state (IDs, Kalman
            # filters) on the predictor; without this it carries across trials.
            predictor = getattr(self._yolo_model, "predictor", None)
            for tracker in getattr(predictor, "trackers", None) or []:
                tracker.reset()
            # Reset frame skipping state
            self._frame_counter = 0
            self._last_detections = []
            self._last_tracked = []
            self._last_motion = MotionResult(False, 0.0)
            # Reset zone tracker
            if self._zone_tracker:
                self._zone_tracker.reset()
            if self._bg_subtractor:
                # Recreate background subtractor to reset learning
                self._bg_subtractor = cv2.createBackgroundSubtractorMOG2(
                    history=500, varThreshold=self._settings.motion_threshold, detectShadows=True
                )

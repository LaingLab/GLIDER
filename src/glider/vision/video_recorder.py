"""
Video Recorder - Record video synced with experiment lifecycle.

Records video to file synchronized with experiment start/stop,
generating filenames that match the DataRecorder pattern.
"""

import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from enum import Enum, auto
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from glider.vision.frame_writer import FrameWriterThread

if TYPE_CHECKING:
    from glider.vision.camera_manager import CameraManager

logger = logging.getLogger(__name__)


class RecordingState(Enum):
    """State of the video recording."""

    IDLE = auto()
    RECORDING = auto()
    PAUSED = auto()
    FINALIZING = auto()
    ERROR = auto()


@dataclass
class VideoFormat:
    """Video output format configuration."""

    codec: str = "avc1"  # H.264 fourcc; modern, widely-compatible successor to mp4v
    extension: str = ".mp4"
    quality: int = 95  # For JPEG-based codecs

    def to_dict(self) -> dict:
        return {
            "codec": self.codec,
            "extension": self.extension,
            "quality": self.quality,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "VideoFormat":
        return cls(
            codec=data.get("codec", "avc1"),
            extension=data.get("extension", ".mp4"),
            quality=data.get("quality", 95),
        )


#: States in which a recorder holds open writers that stop() must finalize.
#: PAUSED and ERROR included: skipping them left an mp4 with no moov atom.
ACTIVE_STATES = (RecordingState.RECORDING, RecordingState.PAUSED, RecordingState.ERROR)

#: Re-encode with the measured fps when it differs from the header fps by more
#: than this. An 8% miss (27.5 vs 30 fps) shortens an hour-long video by ~5 min.
FPS_CORRECTION_TOLERANCE = 0.01


#: A wall-clock interval further than this from the monotonic one is a clock
#: step (NTP, DST-less manual change), not frame time.
CLOCK_STEP_TOLERANCE_S = 1.0


class FrameClock:
    """Measured frame rate from capture timestamps of the frames written.

    Only intervals between consecutive written frames count; ``break_()``
    (on pause) starts a new segment so paused time is excluded, and stop()'s
    writer drain never enters it.

    Capture timestamps are wall-clock (``time.time()``), and the wall clock
    can step: a +3-day NTP correction mid-run once measured 0.0035 fps and
    the whole file was re-encoded at that rate. Each interval is therefore
    checked against a monotonic clock read at the same tick, and one that
    disagrees by more than ``CLOCK_STEP_TOLERANCE_S`` is not counted.
    """

    def __init__(self, monotonic: Callable[[], float] = time.perf_counter) -> None:
        self._monotonic = monotonic
        self._last: float | None = None
        self._last_mono = 0.0
        self._span = 0.0
        self._intervals = 0

    def tick(self, timestamp: float) -> None:
        now = self._monotonic()
        if self._last is not None:
            interval = timestamp - self._last
            if interval > 0 and abs(interval - (now - self._last_mono)) <= CLOCK_STEP_TOLERANCE_S:
                self._span += interval
                self._intervals += 1
        self._last = timestamp
        self._last_mono = now

    def break_(self) -> None:
        self._last = None

    @property
    def fps(self) -> float | None:
        return self._intervals / self._span if self._span > 0 else None


def correct_video_fps(path: Path, recorded_fps: float, measured_fps: float | None, codec: str):
    """Re-encode *path* at *measured_fps* if the header fps is off by too much."""
    if not measured_fps or recorded_fps <= 0:
        return
    if abs(measured_fps - recorded_fps) / recorded_fps <= FPS_CORRECTION_TOLERANCE:
        return
    logger.info(
        f"FPS drift detected: recorded at {recorded_fps:.2f} fps, "
        f"measured {measured_fps:.2f} fps. Re-encoding {path}..."
    )
    fix_video_fps(path, measured_fps, codec)


def fix_video_fps(video_path: Path, correct_fps: float, codec: str) -> bool:
    """
    Re-encode a video with the correct FPS.

    Args:
        video_path: Path to the video file
        correct_fps: The correct FPS to use
        codec: Preferred fourcc for the re-encode

    Returns:
        True if successful. False leaves the original untouched.
    """
    temp_path = video_path.with_suffix(".temp.mp4")
    try:
        # Read original video
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logger.error(f"Failed to open video for FPS fix: {video_path}")
            return False

        # Get video properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        # From the container index, not from decoding: a frame that fails to
        # decode ends the copy loop below, and it must not end the video.
        expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        # Create new writer with correct FPS (falls back to a compatible codec)
        writer, _ = open_video_writer(temp_path, codec, correct_fps, (width, height))
        if writer is None:
            logger.error("Failed to create temp video writer")
            cap.release()
            return False

        # Copy all frames
        copied = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            writer.write(frame)
            copied += 1

        cap.release()
        writer.release()

        # A damaged frame mid-file stops cap.read(); replacing the original
        # then cut a 300-frame video to 135 frames, and its frame-times CSV
        # no longer matched. A wrong header rate is the lesser harm.
        if copied == 0 or copied < expected:
            logger.error(
                f"FPS fix of {video_path} aborted: read {copied} of {expected} frames; "
                f"keeping the original (header fps unchanged)"
            )
            temp_path.unlink(missing_ok=True)
            return False

        # Replace original with fixed version
        os.replace(str(temp_path), str(video_path))
        logger.info(f"Fixed video FPS to {correct_fps:.2f}")
        return True

    except Exception as e:
        logger.error(f"Failed to fix video FPS: {e}")
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass  # best-effort temp cleanup; the failure is logged above
        return False


# Codec used when the requested codec cannot be opened by the local OpenCV build.
# mp4v (MPEG-4 Part 2) ships in essentially every OpenCV/FFmpeg build, so it is a
# safe last resort that still produces a playable .mp4.
FALLBACK_CODEC = "mp4v"


def open_video_writer(
    path: "Path",
    codec: str,
    fps: float,
    resolution: tuple[int, int],
    fallback_codec: str = FALLBACK_CODEC,
) -> "tuple[cv2.VideoWriter | None, str | None]":
    """
    Create a ``cv2.VideoWriter``, falling back to a compatible codec if needed.

    OpenCV's bundled FFmpeg does not always include every encoder. In particular
    the pip ``opencv-python`` wheels often omit H.264/HEVC for licensing reasons,
    in which case ``cv2.VideoWriter`` reports ``isOpened() == False`` instead of
    raising. When the requested ``codec`` cannot open a writer we retry once with
    ``fallback_codec`` so recording degrades to an older format rather than
    silently producing no file at all.

    Args:
        path: Output file path.
        codec: Preferred OpenCV fourcc code (e.g. ``"avc1"``).
        fps: Frames per second for the output.
        resolution: ``(width, height)`` in pixels.
        fallback_codec: Codec to retry with if ``codec`` is unavailable.

    Returns:
        ``(writer, codec_used)``. ``writer`` is ``None`` (and ``codec_used`` is
        ``None``) only if even the fallback codec failed to open.
    """
    codecs_to_try = [codec]
    if fallback_codec and fallback_codec.lower() != codec.lower():
        codecs_to_try.append(fallback_codec)

    for candidate in codecs_to_try:
        fourcc = cv2.VideoWriter_fourcc(*candidate)
        writer = cv2.VideoWriter(str(path), fourcc, fps, resolution)
        if writer.isOpened():
            if candidate != codec:
                logger.warning(
                    "Codec %r unavailable in this OpenCV build; " "falling back to %r for %s",
                    codec,
                    candidate,
                    path,
                )
            return writer, candidate
        # Release the failed handle before trying the next codec.
        writer.release()

    return None, None


class VideoRecorder:
    """
    Records video synchronized with experiment lifecycle.

    Integrates with GliderCore to automatically start/stop recording
    when experiments run. Saves video files alongside CSV data files
    with matching timestamps.

    Supports dual recording: raw video and annotated video with tracking overlays.
    """

    def __init__(self, camera_manager: "CameraManager"):
        """
        Initialize the video recorder.

        Args:
            camera_manager: CameraManager instance to capture frames from
        """
        self._camera = camera_manager
        self._writer: cv2.VideoWriter | None = None
        self._annotated_writer: cv2.VideoWriter | None = None
        self._writer_thread: FrameWriterThread | None = None
        self._annotated_writer_thread: FrameWriterThread | None = None
        self._state = RecordingState.IDLE
        self._output_dir: Path = Path.cwd()
        self._file_path: Path | None = None
        self._annotated_file_path: Path | None = None
        self._start_time: datetime | None = None
        self._frame_count = 0
        self._annotated_frame_count = 0
        self._recording_fps = 30.0  # Actual FPS used for recording
        self._frame_ts: list[float] = []  # capture time of each raw-video frame
        self._video_format = VideoFormat()
        self._lock = threading.Lock()
        self._frame_callback_registered = False
        self._record_annotated = False  # Whether to also record annotated video
        self._buffer_size: int | None = None  # None = use default
        self._writer_error: BaseException | None = None
        self._error_callback: Callable[[BaseException], None] | None = None
        self._clock = FrameClock()
        # Capture timestamp -> 0-based index in the raw video, so the tracking
        # CSV can name the MP4 frame a row belongs to (frame_index_of).
        self._frame_index: dict[float, int] = {}

    @property
    def is_recording(self) -> bool:
        """Whether video is currently being recorded."""
        return self._state == RecordingState.RECORDING

    @property
    def frames_dropped(self) -> int:
        """Frames the writer thread had to drop in the current/last recording."""
        writer = self._writer_thread
        return int(writer.frames_dropped) if writer is not None else 0

    @property
    def is_paused(self) -> bool:
        """Whether recording is paused."""
        return self._state == RecordingState.PAUSED

    @property
    def state(self) -> RecordingState:
        """Current recording state."""
        return self._state

    @property
    def file_path(self) -> Path | None:
        """Path to the current/last raw video file."""
        return self._file_path

    @property
    def annotated_file_path(self) -> Path | None:
        """Path to the current/last annotated video file."""
        return self._annotated_file_path

    @property
    def record_annotated(self) -> bool:
        """Whether to record annotated video with tracking overlays."""
        return self._record_annotated

    @record_annotated.setter
    def record_annotated(self, value: bool) -> None:
        """Set whether to record annotated video."""
        self._record_annotated = value

    @property
    def frame_count(self) -> int:
        """Number of frames recorded."""
        return self._frame_count

    @property
    def first_frame_timestamp(self) -> float | None:
        """Capture timestamp of the first frame written to the raw video."""
        return self._frame_ts[0] if self._frame_ts else None

    @property
    def frame_timestamps(self) -> list[float]:
        """Capture timestamp of every frame in the raw video, in order (pauses leave gaps)."""
        return self._frame_ts

    @property
    def fps(self) -> float:
        """Frame rate of the raw video: measured from capture timestamps, else the header's."""
        return self._clock.fps or self._recording_fps

    @property
    def duration(self) -> float:
        """Recording duration in seconds."""
        if self._start_time is None:
            return 0.0
        return (datetime.now() - self._start_time).total_seconds()

    def set_output_directory(self, path: Path) -> None:
        """
        Set the output directory for video files.

        Args:
            path: Directory path for video output
        """
        self._output_dir = Path(path)
        self._output_dir.mkdir(parents=True, exist_ok=True)
        logger.debug(f"Video output directory: {self._output_dir}")

    def set_video_format(self, codec: str = "avc1", extension: str = ".mp4") -> None:
        """
        Set the video codec and file extension.

        Args:
            codec: OpenCV fourcc codec code (e.g., "avc1", "mp4v", "XVID", "MJPG").
                If the codec is unavailable in the local OpenCV build, recording
                falls back to ``mp4v`` automatically.
            extension: File extension (e.g., ".mp4", ".avi")
        """
        self._video_format = VideoFormat(codec=codec, extension=extension)
        logger.debug(f"Video format: {codec} ({extension})")

    def _generate_filename(self, experiment_name: str) -> str:
        """
        Generate filename matching DataRecorder pattern.

        Args:
            experiment_name: Name of the experiment

        Returns:
            Formatted filename
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        # Sanitize name
        safe_name = "".join(c if c.isalnum() or c in "._- " else "_" for c in experiment_name)
        safe_name = safe_name.strip().replace(" ", "_") or "experiment"
        return f"{safe_name}_{timestamp}{self._video_format.extension}"

    async def start(
        self, experiment_name: str = "experiment", record_annotated: bool = False
    ) -> Path:
        """
        Start recording video.

        Args:
            experiment_name: Name for the video file
            record_annotated: Whether to also record annotated video with overlays

        Returns:
            Path to the raw video file being created
        """
        if self._state == RecordingState.RECORDING:
            logger.warning("Recording already in progress")
            return self._file_path
        if self._state in ACTIVE_STATES:
            # Paused or errored: finalize it rather than overwrite live writers.
            await self.stop()

        self._record_annotated = record_annotated
        self._writer_error = None
        self._clock = FrameClock()

        # Generate filename for raw video
        filename = self._generate_filename(experiment_name)
        self._file_path = self._output_dir / filename
        self._start_time = datetime.now()
        self._frame_count = 0
        self._annotated_frame_count = 0
        self._frame_ts = []
        self._frame_index = {}

        # Get camera settings for video writer
        settings = self._camera.settings

        # Use measured FPS if camera is already streaming, otherwise use configured FPS
        # This helps when actual frame rate is lower due to processing overhead
        actual_fps = self._camera.current_fps
        recording_fps = actual_fps if actual_fps > 1.0 else settings.fps
        self._recording_fps = recording_fps
        logger.debug(
            f"Recording at {recording_fps:.1f} fps (measured: {actual_fps:.1f}, configured: {settings.fps})"
        )

        # Build FrameWriterThread kwargs
        fwt_kwargs = {}
        if self._buffer_size is not None:
            fwt_kwargs["max_queue_size"] = self._buffer_size

        with self._lock:
            # Create raw video writer (falls back to a compatible codec if needed)
            self._writer, _ = open_video_writer(
                self._file_path,
                self._video_format.codec,
                recording_fps,
                settings.resolution,
            )

            if self._writer is None:
                logger.error(f"Failed to create video writer: {self._file_path}")
                raise RuntimeError(f"Failed to create video file: {self._file_path}")

            self._writer_thread = FrameWriterThread(
                self._writer,
                error_callback=self._on_writer_error,
                frame_size=settings.resolution,
                **fwt_kwargs,
            )
            self._writer_thread.start()

            # Create annotated video writer if requested
            if self._record_annotated:
                annotated_filename = self._generate_filename(f"{experiment_name}_annotated")
                self._annotated_file_path = self._output_dir / annotated_filename
                self._annotated_writer, _ = open_video_writer(
                    self._annotated_file_path,
                    self._video_format.codec,
                    recording_fps,
                    settings.resolution,
                )
                if self._annotated_writer is None:
                    logger.warning(
                        f"Failed to create annotated video writer: {self._annotated_file_path}"
                    )
                else:
                    self._annotated_writer_thread = FrameWriterThread(
                        self._annotated_writer,
                        error_callback=self._on_writer_error,
                        frame_size=settings.resolution,
                        **fwt_kwargs,
                    )
                    self._annotated_writer_thread.start()
                    logger.info(f"Recording annotated video to {self._annotated_file_path}")

        # Register frame callback
        if not self._frame_callback_registered:
            self._camera.on_frame(self._on_frame)
            self._frame_callback_registered = True

        self._state = RecordingState.RECORDING
        logger.info(f"Started recording to {self._file_path} at {recording_fps:.1f} fps")
        return self._file_path

    def _on_writer_error(self, exc: BaseException) -> None:
        """
        Handle an unrecoverable writer error from a FrameWriterThread.

        Called from the writer thread. Transitions the recorder into the
        ERROR state so subsequent frames are rejected and callers can
        observe the failure via ``state``/``writer_error``.
        """
        self._writer_error = exc
        # Only move to ERROR from states where we're still accepting frames;
        # if we're already FINALIZING we're just tearing down anyway.
        if self._state in (RecordingState.RECORDING, RecordingState.PAUSED):
            self._state = RecordingState.ERROR
        logger.error(f"VideoRecorder: writer aborted due to {exc!r}")
        # The log alone reached nobody: the run carried on with no video.
        callback = self._error_callback
        if callback is not None:
            try:
                callback(exc)
            except Exception:
                logger.exception("VideoRecorder error callback raised")

    def set_error_callback(self, callback: Callable[[BaseException], None] | None) -> None:
        """Register a callback for a writer that aborted. Called on the writer thread."""
        self._error_callback = callback

    @property
    def writer_error(self) -> BaseException | None:
        """The exception that caused the writer to abort, if any."""
        return self._writer_error

    def frame_index_of(self, timestamp: float) -> int | None:
        """0-based index in this run's raw video of the frame captured at *timestamp*.

        None if that frame is not in the video (paused, dropped by a full
        writer queue, or captured before the recording started).
        """
        return self._frame_index.get(timestamp)

    def _on_frame(self, frame: np.ndarray, timestamp: float) -> None:
        """
        Handle incoming frame for recording (raw video).

        Enqueues the frame for async writing by the FrameWriterThread.

        Args:
            frame: Frame from camera
            timestamp: Frame timestamp
        """
        if self._state != RecordingState.RECORDING:
            return

        if self._writer_thread is not None:
            if self._writer_thread.enqueue(frame.copy()):
                self._frame_ts.append(timestamp)
                self._frame_index[timestamp] = self._frame_count
                self._frame_count += 1
                self._clock.tick(timestamp)
            else:
                dropped = self._writer_thread.frames_dropped
                if dropped == 1 or dropped % 100 == 0:
                    logger.warning(f"VideoRecorder: frame dropped (total dropped: {dropped})")

    def write_annotated_frame(self, frame: np.ndarray) -> bool:
        """
        Write an annotated frame (with tracking overlays) to the annotated video.

        This should be called with frames that have been processed by CVProcessor
        with overlays drawn.

        Args:
            frame: Annotated frame with overlays

        Returns:
            True if frame was written (enqueued)
        """
        if self._state != RecordingState.RECORDING:
            return False

        if not self._record_annotated:
            return False

        if self._annotated_writer_thread is not None:
            if self._annotated_writer_thread.enqueue(frame.copy()):
                self._annotated_frame_count += 1
                return True
            else:
                dropped = self._annotated_writer_thread.frames_dropped
                if dropped == 1 or dropped % 100 == 0:
                    logger.warning(
                        f"VideoRecorder: annotated frame dropped (total dropped: {dropped})"
                    )
        return False

    async def stop(self) -> Path | None:
        """
        Stop recording and finalize video files.

        Finalizes from RECORDING, PAUSED and ERROR; a no-op when idle.

        Returns:
            Path to the saved raw video file, or None if not recording
        """
        if self._state not in ACTIVE_STATES:
            return None

        self._state = RecordingState.FINALIZING
        try:
            return self._finalize()
        finally:
            # A failure part-way must not leave FINALIZING behind: every later
            # start() would treat the recorder as busy.
            self._state = RecordingState.IDLE

    def _finalize(self) -> Path | None:
        # Drain writer threads (flushes buffered frames) before releasing writers
        if self._writer_thread is not None:
            self._writer_thread.stop(timeout=30.0)
            self._writer_thread = None

        if self._annotated_writer_thread is not None:
            self._annotated_writer_thread.stop(timeout=30.0)
            self._annotated_writer_thread = None

        with self._lock:
            if self._writer is not None:
                self._writer.release()
                self._writer = None

            if self._annotated_writer is not None:
                self._annotated_writer.release()
                self._annotated_writer = None

        saved_path = self._file_path
        duration = self.duration

        # Correct the header fps from the frames' capture timestamps: wall-clock
        # duration would include the writer drain and any paused time.
        codec = self._video_format.codec
        measured_fps = self._clock.fps
        if saved_path is not None:
            correct_video_fps(saved_path, self._recording_fps, measured_fps, codec)
        if measured_fps and self._record_annotated and self._annotated_file_path:
            if self._frame_count > 0 and self._annotated_frame_count > 0:
                # Annotated frames span the same time as the raw ones.
                annotated_fps = measured_fps * self._annotated_frame_count / self._frame_count
                correct_video_fps(
                    self._annotated_file_path, self._recording_fps, annotated_fps, codec
                )

        logger.info(
            f"Stopped recording. Saved to {saved_path} "
            f"({self._frame_count} frames, {duration:.1f}s)"
        )
        if self._record_annotated and self._annotated_file_path:
            logger.info(
                f"Annotated video saved to {self._annotated_file_path} "
                f"({self._annotated_frame_count} frames)"
            )
        return saved_path

    async def pause(self) -> None:
        """Pause recording (frames will be skipped)."""
        if self._state == RecordingState.RECORDING:
            self._state = RecordingState.PAUSED
            self._clock.break_()  # paused time is not frame time
            logger.info("Recording paused")

    async def resume(self) -> None:
        """Resume recording after pause."""
        if self._state == RecordingState.PAUSED:
            self._state = RecordingState.RECORDING
            logger.info("Recording resumed")

    def write_frame(self, frame: np.ndarray) -> bool:
        """
        Manually write a frame to the video.

        Useful for writing processed/annotated frames.

        Args:
            frame: Frame to write

        Returns:
            True if frame was written (enqueued)
        """
        if self._state != RecordingState.RECORDING:
            return False

        if self._writer_thread is not None:
            if self._writer_thread.enqueue(frame.copy()):
                self._frame_count += 1
                return True
        return False

    def set_buffer_size(self, max_frames: int) -> None:
        """
        Set the frame buffer size for the writer thread.

        Must be called before start(). Has no effect on an active recording.

        Args:
            max_frames: Maximum number of frames to buffer.
        """
        self._buffer_size = max_frames

    def get_recording_info(self) -> dict:
        """
        Get information about the current recording.

        Returns:
            Dictionary with recording details
        """
        info = {
            "state": self._state.name,
            "file_path": str(self._file_path) if self._file_path else None,
            "annotated_file_path": (
                str(self._annotated_file_path) if self._annotated_file_path else None
            ),
            "frame_count": self._frame_count,
            "annotated_frame_count": self._annotated_frame_count,
            "record_annotated": self._record_annotated,
            "duration": self.duration,
            "start_time": self._start_time.isoformat() if self._start_time else None,
            "format": self._video_format.to_dict(),
            "frames_dropped": 0,
            "buffer_depth": 0,
            "buffer_max": 0,
        }
        if self._writer_thread is not None:
            info["frames_dropped"] = self._writer_thread.frames_dropped
            info["buffer_depth"] = self._writer_thread.queue_depth
            info["buffer_max"] = self._writer_thread.max_queue_size
        return info

"""Looping clip viewer for the active-learning UI.

Unlike a general video player, this widget plays exactly one short
clip on repeat. ``set_clip(path, start_frame, end_frame, fps)`` seeks
to ``start_frame``, plays forward to ``end_frame``, and snaps back to
``start_frame``. The user makes a decision; the UI then calls
``set_clip`` again with the next clip and the loop continues.

Implementation
--------------

* ``cv2.VideoCapture`` for frame-accurate decoding (same trade-off as
  the deleted BORIS player — QMediaPlayer can't reliably land on
  arbitrary frames over H.264).
* A ``QTimer`` ticks at ``1000 / fps`` ms during playback. On each
  tick we read one frame and ``setPixmap`` on the underlying QLabel.
* When the current frame reaches ``end_frame`` we seek back to
  ``start_frame``. We DON'T re-open the capture between loops — that
  would be slow — we just call ``cap.set(POS_FRAMES, start_frame)``.

The widget is a ``QLabel`` so the parent can drop it into a layout
and apply size policies without an extra wrapping container.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QLabel, QSizePolicy

from glider.gui.styles import colors, radius
from glider.vision.video_source import ExactFrameReader

if TYPE_CHECKING:
    from glider.gui.behavior.annotator.capture_cache import VideoCaptureCache

logger = logging.getLogger(__name__)


class ClipPlayer(QLabel):
    """Looping clip viewer. One clip at a time, plays on repeat."""

    #: The frame index just put on screen. Emitted on every displayed frame,
    #: including the seek back to the loop start. Anything drawn alongside the
    #: video (the speed trace's playhead) has to follow the frame the viewer
    #: is actually looking at, not the decoder's read-ahead position -- cv2
    #: advances POS_FRAMES past the frame it just handed back, so those two
    #: differ by one and the wrong choice puts the playhead permanently off.
    frame_changed = Signal(int)

    def __init__(
        self,
        parent=None,
        capture_cache: VideoCaptureCache | None = None,
    ):
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet(
            f"background: {colors.CANVAS}; color: {colors.TEXT_MUTED}; border-radius: {radius.MEDIUM}px;"
        )
        self.setMinimumSize(640, 360)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setText("(no clip loaded)")

        self._capture_cache = capture_cache  # may be None for legacy single-clip use
        self._cap = None  # only used when capture_cache is None
        self._reader: ExactFrameReader | None = None
        self._cap_path: Path | None = None
        self._start_frame: int = 0
        self._end_frame: int = 0
        self._current_frame: int = 0
        self._fps: float = 30.0  # replaced by every set_clip
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._on_tick)

        #: Called with (bgr_frame, frame_index) just before display; returns the
        #: frame to show. Set by the annotator to draw pose. None = draw nothing.
        self.frame_overlay: Callable[[np.ndarray, int], np.ndarray] | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def set_clip(
        self,
        video_path: str | Path,
        start_frame: int,
        end_frame: int,
        fps: float | None = None,
    ) -> bool:
        """Switch to a new clip and start playing it on loop.

        ``fps`` is the playback rate; None plays at the video's own header
        rate, and only a header with none falls back to 30 fps (logged).

        Returns True on success. Returns False (and shows a placeholder
        message) if the video can't be opened.
        """
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.release()
            self.setText("OpenCV not installed.\n\npip install opencv-python")
            return False

        path = Path(video_path)
        if not path.exists():
            # Drop the previous clip's capture, not just its timer: a trim drag
            # on this clip calls set_loop_bounds, which would otherwise seek
            # and show the *previous* video's frames under this clip's indices.
            self.release()
            self.setText(f"clip not found:\n{path.name}")
            return False

        # Resolve the capture: cache first (multi-video), fall back to the
        # single-instance private capture (legacy single-video flow).
        if self._capture_cache is not None:
            try:
                self._cap = self._capture_cache.get(path)
                self._cap_path = path
                # A cached capture is shared, so anyone else may have moved it
                # since we last read. A fresh reader starts from "position
                # unknown" and rewinds once rather than trusting a stale count.
                self._reader = ExactFrameReader(self._cap)
            except OSError:
                self.release()  # see the missing-file branch above
                self.setText(f"couldn't open\n{path.name}")
                return False
        else:
            # Re-open the capture only when the source file changes; for
            # back-to-back clips from the same video, just seek.
            if self._cap is None or self._cap_path != path:
                self._open_capture(path)
                if self._cap is None:
                    return False

        self._start_frame = max(0, int(start_frame))
        self._end_frame = max(self._start_frame + 1, int(end_frame))
        if fps is None:
            fps = self._header_fps()
        self._fps = float(max(fps, 1e-3))
        self._seek_to_start()

        interval = max(int(round(1000.0 / self._fps)), 1)
        self._timer.start(interval)
        return True

    def _header_fps(self) -> float:
        """The open capture's own frame rate, or 30 when its header has none."""
        import cv2

        rate = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0) if self._cap is not None else 0.0
        if rate > 0 and rate == rate:  # not NaN
            return rate
        logger.warning("%s has no frame rate in its header; playing at 30 fps", self._cap_path)
        return 30.0

    def set_loop_bounds(self, start_frame: int, end_frame: int) -> None:
        """Change the loop range ``[start_frame, end_frame)`` in place.

        Used by the trim editor: dragging a handle updates the loop so the
        preview always shows the current trim, without re-opening the
        capture. ``end_frame`` is forced above ``start_frame``. Seeks to
        the new start when a capture is open; otherwise just records the
        bounds (the next :meth:`set_clip` / tick will honour them).
        """
        self._start_frame = max(0, int(start_frame))
        self._end_frame = max(self._start_frame + 1, int(end_frame))
        if self._cap is not None:
            self._seek_to_start()

    def loop_bounds(self) -> tuple[int, int]:
        return (self._start_frame, self._end_frame)

    def stop(self) -> None:
        """Stop playback and clear the surface."""
        self._stop_timer()
        self.setText("(stopped)")

    def release(self) -> None:
        """Release the privately-owned capture, if any. No-op when the capture
        comes from an injected VideoCaptureCache — the cache owns lifecycle."""
        self._stop_timer()
        if self._capture_cache is None and self._cap is not None:
            self._cap.release()
        self._cap = None
        self._reader = None
        self._cap_path = None

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _open_capture(self, path: Path) -> None:
        import cv2

        if self._cap is not None:
            self._cap.release()
            self._cap = None
            self._reader = None
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            self.setText(f"failed to open\n{path.name}")
            self._cap = None
            self._reader = None
            self._cap_path = None
            return
        self._cap = cap
        self._cap_path = path
        self._reader = ExactFrameReader(cap)

    def _seek_to_start(self) -> None:
        # Exact, not approximate: frame_changed drives the pose overlay, and a
        # seek that lands a few frames off makes every index this clip reports
        # wrong for as long as it plays.
        if self._cap is None or self._reader is None:
            return
        frame_bgr = self._reader.read(self._start_frame)
        self._current_frame = self._start_frame
        if frame_bgr is not None:
            if self.frame_overlay is not None:
                frame_bgr = self.frame_overlay(frame_bgr, self._start_frame)
            self._display_bgr(frame_bgr)
            self._current_frame = self._start_frame + 1
            self.frame_changed.emit(self._start_frame)

    def _on_tick(self) -> None:
        if self._cap is None:
            self._stop_timer()
            return
        if self._current_frame >= self._end_frame:
            # End of clip → loop back to start.
            self._seek_to_start()
            return
        frame_bgr = self._reader.read(self._current_frame) if self._reader else None
        if frame_bgr is None:
            # Reached end of file unexpectedly; treat as end-of-clip.
            self._seek_to_start()
            return
        shown = self._current_frame
        self._current_frame += 1
        if self.frame_overlay is not None:
            frame_bgr = self.frame_overlay(frame_bgr, shown)
        self._display_bgr(frame_bgr)
        self.frame_changed.emit(shown)

    def _stop_timer(self) -> None:
        if self._timer.isActive():
            self._timer.stop()

    def _display_bgr(self, frame_bgr: np.ndarray) -> None:
        h, w = frame_bgr.shape[:2]
        frame_rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        qimg = QImage(
            frame_rgb.data,
            w,
            h,
            frame_rgb.strides[0],
            QImage.Format.Format_RGB888,
        )
        pix = QPixmap.fromImage(qimg)
        pix = pix.scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setPixmap(pix)

    def __del__(self):  # pragma: no cover
        try:
            if self._capture_cache is None and self._cap is not None:
                self._cap.release()
        # __del__ may run at interpreter exit, when logging is unsafe.
        except Exception:  # noqa: S110
            pass

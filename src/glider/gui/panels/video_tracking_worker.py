"""
VideoTrackingWorker — Qt adapter around VideoTrackingRunner.

Owns no business logic; it forwards the runner's progress/finished/failed as
Qt signals and exposes cancel(). Move it to a QThread (or call run() in a
worker thread) so the batch pass never blocks the UI.
"""

from __future__ import annotations

import logging

from PySide6.QtCore import QObject, Signal

from glider.core.error_text import short_reason
from glider.vision.cv_processor import CVProcessor
from glider.vision.video_tracking_runner import VideoTrackingConfig, VideoTrackingRunner

logger = logging.getLogger(__name__)


class VideoTrackingWorker(QObject):
    progress = Signal(int, int)  # done, total
    preview = Signal(object, int)  # annotated_frame (np.ndarray BGR), frame_index
    finished = Signal(str)  # output_dir
    cancelled = Signal(str)  # output_dir holding the partial results
    failed = Signal(str)  # message

    def __init__(
        self, config: VideoTrackingConfig, cv_processor: CVProcessor | None = None
    ) -> None:
        super().__init__()
        self._runner = VideoTrackingRunner(config, cv_processor=cv_processor)
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        try:
            out = self._runner.run(
                progress_cb=lambda d, t: self.progress.emit(d, t),
                cancel_cb=lambda: self._cancelled,
                frame_cb=lambda frame, n: self.preview.emit(frame, n),
            )
            # run() also returns normally on cancel; the outputs are truncated
            # and must not be reported as a completed run.
            (self.cancelled if self._cancelled else self.finished).emit(str(out))
        except Exception as exc:  # surfaced to the panel, never crashes the UI
            logger.exception("VideoTrackingWorker failed")
            self.failed.emit(short_reason(exc))

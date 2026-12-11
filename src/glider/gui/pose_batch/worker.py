"""QObject worker running the Qt-free batch core off the UI thread.

Follows :mod:`glider.gui.behavior.workers`: move an instance onto a QThread,
call :meth:`PoseBatchWorker.run` from the thread's ``started`` signal, and never
let an exception escape into the thread — ``run()`` catches broadly and reports
through ``failed``.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

from PySide6.QtCore import QObject, Signal

from glider.core.error_text import short_reason
from glider.vision.pose import batch as batch_core

# A 30 fps hour-long video would emit ~108,000 cross-thread signals; throttle
# per-frame updates so the Qt event queue isn't flooded by the progress bar.
_PROGRESS_INTERVAL_S = 0.1


class PoseBatchWorker(QObject):
    """Drives :func:`glider.vision.pose.batch.run_batch` and reports progress."""

    progress = Signal(int, int)  # video index, total videos
    video_progress = Signal(int, int)  # frames done, total frames (0 = unknown)
    log = Signal(str)
    finished = Signal(object)  # BatchResult
    failed = Signal(str)  # preflight failure — no video ran

    def __init__(
        self,
        videos,
        model_path,
        keypoint_names,
        *,
        conf=0.25,
        device=None,
        require_gpu=False,
        overwrite=False,
        filtering=None,
        zones=None,
        arenas=None,
        gate=None,
        n_animals=1,
        pup_model=None,
        litter_size=0,
        model_task=None,
        zone_keypoint=None,
    ):
        super().__init__()
        self._videos = list(videos)
        self._model_path = Path(model_path)
        self._names = list(keypoint_names)
        self._conf = conf
        self._device = device
        self._require_gpu = require_gpu
        self._overwrite = overwrite
        self._filtering = filtering
        # Centre zones per video, when arenas have been drawn. Scored from the
        # track as each video finishes, so no second pass over the video.
        self._zones = zones or {}
        # Both halves of inference-time gating. ``arenas`` also re-ranks
        # multi-detection frames inside infer_video, which no post-hoc pass can
        # redo -- the losing candidate never reaches a file. Keyed by resolved
        # video path, the way run_batch looks them up.
        self._arenas = arenas or {}
        self._gate = gate
        self._n_animals = n_animals
        # The optional pup segmentation pass; run_batch skips it without a model.
        self._pup_model = pup_model
        self._litter_size = litter_size
        # A segmentation or detection model tracks one point, which run_batch
        # names itself; zones are then scored from that point. Forwarded only
        # when set, so a pose run calls run_batch exactly as before.
        self._extra = {
            key: value
            for key, value in (("model_task", model_task), ("zone_keypoint", zone_keypoint))
            if value is not None
        }
        self._cancel = threading.Event()
        self._last_emit = 0.0

    def cancel(self) -> None:
        """Ask the batch to stop. Thread-safe: called from the GUI thread."""
        self._cancel.set()

    def is_cancelled(self) -> bool:
        return self._cancel.is_set()

    def _on_event(self, event: batch_core.BatchEvent) -> None:
        kind = batch_core.EventKind
        name = event.video.name
        position = f"[{event.index + 1}/{event.total}]"

        if event.kind is kind.STARTED:
            self.progress.emit(event.index, event.total)
            self._last_emit = 0.0
            self.video_progress.emit(0, 0)
            self.log.emit(f"{position} {name}")
        elif event.kind is kind.WROTE:
            # The full path: the name alone left people searching for a file
            # that had been written beside its video all along.
            self.log.emit(f"    wrote {event.output}")
        elif event.kind is kind.SKIPPED and event.message:
            self.log.emit(f"    {event.message}")  # a part kept, e.g. its pups file
        elif event.kind is kind.SKIPPED:
            self.log.emit(f"{position} {name} — skipped (output exists)")
        elif event.kind is kind.FAILED:
            self.log.emit(f"    FAILED: {event.message}")
        elif event.kind is kind.CANCELLED:
            self.log.emit("Cancelled.")

    def _on_frame(self, done: int, total: int) -> None:
        # perf_counter, not monotonic: on Windows monotonic ticks every 15.6 ms.
        now = time.perf_counter()
        # Always emit the final frame so the bar lands on 100%.
        if now - self._last_emit >= _PROGRESS_INTERVAL_S or (total and done >= total):
            self._last_emit = now
            self.video_progress.emit(done, total)

    def run(self) -> None:
        try:
            result = batch_core.run_batch(
                self._videos,
                self._model_path,
                self._names,
                conf=self._conf,
                device=self._device,
                require_gpu=self._require_gpu,
                overwrite=self._overwrite,
                filtering=self._filtering,
                on_event=self._on_event,
                cancel_cb=self._cancel.is_set,
                progress_cb=self._on_frame,
                zones=self._zones,
                arenas=self._arenas,
                gate=self._gate,
                n_animals=self._n_animals,
                pup_model=self._pup_model,
                litter_size=self._litter_size,
                **self._extra,
            )
        except Exception as e:  # surface as a UI message, never crash the thread
            self.failed.emit(short_reason(e))
            return
        self.log.emit(result.summary)
        self.finished.emit(result)

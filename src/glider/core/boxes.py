"""Multi-box runs: each box records as its own session.

A flow with several named StartExperiment nodes runs several boxes (rigs) at
once. Each box can name a camera and a subject on its Start node. When the
run starts, every box gets:

* a folder inside the run folder, named for the box;
* its own data CSV and event log, covering only the devices its chain drives,
  with the box and its subject in the header;
* its camera's video, written into that folder;
* a ``box.json`` manifest: box, subject, camera, start and end times, files.

The box's recordings stop when its End is reached, not when the run ends, so
a four-box rig gives four self-contained sessions from one run. The run folder
keeps the whole-run event log and data CSV as before.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

MANIFEST_NAME = "box.json"


def box_folder_name(box: str) -> str:
    """A folder name for *box*: its name with anything unsafe replaced."""
    safe = "".join(c if c.isalnum() or c in "._- " else "_" for c in str(box))
    return safe.strip().replace(" ", "_") or "box"


class BoxHardwareView:
    """A HardwareManager that shows only one box's devices.

    The recorders read ``devices`` and ``boards`` and nothing box-specific, so
    handing them this view gives each box its own device columns and event
    subscriptions without a second copy of the recorders. Everything else is
    the real manager's.
    """

    def __init__(self, hardware_manager: Any, device_ids: list[str]):
        self._hw = hardware_manager
        self._device_ids = list(device_ids)

    @property
    def devices(self) -> dict[str, Any]:
        everything = self._hw.devices
        return {d: everything[d] for d in self._device_ids if d in everything}

    @property
    def boards(self) -> dict[str, Any]:
        """The boards this box's devices are on (several boxes may share one)."""
        wanted = set()
        for device in self.devices.values():
            board = getattr(device, "_board", None) or getattr(device, "board", None)
            if board is not None:
                wanted.add(id(board))
        return {k: b for k, b in self._hw.boards.items() if id(b) in wanted}

    def __getattr__(self, name: str) -> Any:
        return getattr(self._hw, name)


@dataclass
class BoxRecording:
    """One box's session within a multi-box run."""

    box: str
    folder: Path
    subject: Any = None
    camera_id: str | None = None
    data_recorder: Any = None
    event_logger: Any = None
    video_path: Path | None = None
    devices: list[str] = field(default_factory=list)
    started_at: datetime = field(default_factory=datetime.now)
    ended_at: datetime | None = None
    ended_by: str = ""
    finished: bool = False

    def mark_ended(self, how: str) -> None:
        """Stamp the box's end, once: the first call wins."""
        if self.ended_at is None:
            self.ended_at = datetime.now()
            self.ended_by = how

    def manifest(self) -> dict[str, Any]:
        def rel(path: Path | None) -> str | None:
            if path is None:
                return None
            try:
                return str(Path(path).relative_to(self.folder))
            except ValueError:
                return str(path)

        subject = self.subject
        subject_dict = subject.to_dict() if hasattr(subject, "to_dict") else None
        duration = (
            (self.ended_at - self.started_at).total_seconds() if self.ended_at is not None else None
        )
        return {
            "box": self.box,
            "subject": subject_dict,
            "camera_id": self.camera_id,
            "devices": list(self.devices),
            "started_at": self.started_at.isoformat(timespec="milliseconds"),
            "ended_at": (
                self.ended_at.isoformat(timespec="milliseconds") if self.ended_at else None
            ),
            "duration_s": round(duration, 3) if duration is not None else None,
            "ended_by": self.ended_by,
            "files": {
                "video": rel(self.video_path),
                "frame_times": rel(self._frame_times_file()),
                "data": rel(getattr(self.data_recorder, "file_path", None)),
                "events": rel(getattr(self.event_logger, "file_path", None)),
            },
        }

    def _frame_times_file(self) -> Path | None:
        """The video's per-frame capture times, once the recorder has saved them."""
        if self.video_path is None:
            return None
        from glider.vision.multi_video_recorder import frame_times_path

        path = frame_times_path(Path(self.video_path))
        return path if path.exists() else None

    def write_manifest(self) -> Path | None:
        path = self.folder / MANIFEST_NAME
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(self.manifest(), indent=2), encoding="utf-8")
        except OSError:
            logger.exception("Could not write %s", path)
            return None
        return path


def find_subject(session: Any, ref: str | None) -> Any:
    """The session's subject whose internal id or subject ID is *ref*."""
    if not ref:
        return None
    metadata = getattr(session, "metadata", None)
    for subject in getattr(metadata, "subjects", None) or ():
        if ref in (getattr(subject, "id", None), getattr(subject, "subject_id", None)):
            return subject
    return None

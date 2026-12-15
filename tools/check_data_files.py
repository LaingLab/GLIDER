"""Fail if lab data, video or model weights are tracked in this repository.

The repository is public; recordings, pose CSVs, tracked boxes and trained
weights belong on the lab share. ``.gitignore`` keeps them out of a plain
``git add``, but not out of ``git add -f`` or a file added before the rule
existed, so CI runs this over every tracked file.

A file is refused if its extension or name marks it as data, or if it is
larger than :data:`MAX_BYTES`, unless it is one of the deliberate assets in
:data:`ALLOWED`. Adding to that list is a decision made in review, not a way
around the check.

Run locally with ``python tools/check_data_files.py``.
"""

from __future__ import annotations

import fnmatch
import subprocess
import sys
from pathlib import Path

#: Anything larger is refused, whatever it is called.
MAX_BYTES = 5 * 1024 * 1024

#: Deliberately tracked: a demo video and the two bundled detector weights.
ALLOWED = frozenset(
    {
        "examples/assets/tiger.mp4",
        "models/model_small.pt",
        "models/model_medium.pt",
    }
)

#: Video, arrays, weights and the files GLIDER writes beside a recording.
DATA_PATTERNS = (
    "*.mp4",
    "*.avi",
    "*.mov",
    "*.mkv",
    "*.h264",
    "*.mjpeg",
    "*.npz",
    "*.npy",
    "*.pt",
    "*.pth",
    "*.onnx",
    "*.h5",
    "*.slp",
    "*.pkl",
    "*DLC_*.csv",
    "*.meta.json",
    "*_tracking.csv",
    "*_events.csv",
    "*_timing.csv",
    "*_keypoints.csv",
)


def problems(paths: list[str], root: Path) -> list[str]:
    """Why each tracked path in *paths* may not be tracked; empty if all are fine."""
    found = []
    for path in paths:
        if path in ALLOWED:
            continue
        name = Path(path).name.lower()
        pattern = next((p for p in DATA_PATTERNS if fnmatch.fnmatch(name, p.lower())), None)
        if pattern is not None:
            found.append(f"{path}: data file ({pattern})")
            continue
        try:
            size = (root / path).stat().st_size
        except OSError:
            continue  # deleted in the working tree; git will say so
        if size > MAX_BYTES:
            found.append(
                f"{path}: {size / 1024 / 1024:.1f} MB, over {MAX_BYTES // 1024 // 1024} MB"
            )
    return found


def main() -> int:
    root = Path(
        subprocess.run(
            ["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True
        ).stdout.strip()
    )
    tracked = subprocess.run(
        ["git", "ls-files", "-z"], cwd=root, capture_output=True, text=True, check=True
    ).stdout.split("\0")
    found = problems([p for p in tracked if p], root)
    if not found:
        print("No data files tracked.")
        return 0
    print("These files must not be in the repository (it is public):", file=sys.stderr)
    for line in found:
        print(f"  {line}", file=sys.stderr)
    print(
        "Remove them with `git rm --cached <path>` and keep them on the lab share. "
        "A deliberate asset goes in ALLOWED in tools/check_data_files.py.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())

"""Whether this Python can train a model, so the annotator can say so up front.

Labelling needs only OpenCV and is never disabled, but training and the Auto
(SAM) tool need Ultralytics, which is only in the optional ``[vision]`` extra.
Without this probe the first sign was a training run that started, failed on
``import ultralytics`` and left the user to read the log.

Mirrors :mod:`glider.gui.pose_batch.availability`: an
``importlib.util.find_spec`` probe, which finds the package without importing
it (importing Ultralytics pulls in PyTorch and takes seconds).
"""

from __future__ import annotations

import importlib.util

__all__ = ["TRAINING_DEPS_NOTICE", "missing_training_deps", "training_available"]

#: (import name, pip name shown to the user)
_REQUIRED = [("ultralytics", "ultralytics")]

#: Shown in the grid header, on Train Model's tooltip and in the Train dialog.
TRAINING_DEPS_NOTICE = (
    "Labelling works without it, but training and the Auto (SAM) tool need the "
    "vision extra: pip install glider[vision]"
)


def missing_training_deps() -> list[str]:
    """The pip names of any missing dependencies; empty when training can run."""
    return [pip for mod, pip in _REQUIRED if importlib.util.find_spec(mod) is None]


def training_available() -> bool:
    """True when Ultralytics is installed in this Python.

    Not memoized, unlike the Batch Pose probe: it runs once per window or
    dialog, ``find_spec`` is cheap, and a user who installs the extra and
    reopens the annotator should not have to restart GLIDER to be believed.
    """
    return not missing_training_deps()

"""
GLIDER - General Laboratory Interface for Design, Experimentation, and Recording

A modular experimental orchestration platform for laboratory hardware control
through visual flow-based programming.
"""

import os as _os

# GLIDER's Qt binding is PySide6. pyqtgraph, matplotlib's Qt backend and qasync
# each pick a binding on their own and would take PySide6 if it is also
# installed (an older Pi image has it from apt). Two bindings in one process
# crash, so name ours before anything imports them. setdefault leaves an
# explicit choice by the user alone.
_os.environ.setdefault("QT_API", "pyside6")
_os.environ.setdefault("PYQTGRAPH_QT_LIB", "PySide6")

from glider._version import __version__  # noqa: E402

__author__ = "LaingLab"

__all__ = ["GliderCore", "ExperimentSession", "__version__"]


def __getattr__(name: str):
    # Lazy, so importing any glider submodule does not drag in the core (and
    # OpenCV with it): the launch splash runs in its own process and has to be
    # up in a fraction of a second.
    if name == "GliderCore":
        from glider.core.glider_core import GliderCore

        return GliderCore
    if name == "ExperimentSession":
        from glider.core.experiment_session import ExperimentSession

        return ExperimentSession
    raise AttributeError(f"module 'glider' has no attribute {name!r}")

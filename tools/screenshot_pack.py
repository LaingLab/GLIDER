"""Render every GLIDER window and dialog to PNG, for the screen-by-screen review.

Builds a "screenshot pack" (LL-57): each window and dialog in its empty state
and, where it has one, with an example loaded; under an OS-light and an
OS-dark palette; at 1280x800 and 1920x1080. The Pi runner is also drawn at its
800x480 kiosk size. The same command run after the review's fixes gives the
"after" set to compare against.

Everything renders offscreen (``QT_QPA_PLATFORM=offscreen``) with
``QWidget.grab()``. Nothing touches the developer's real settings, config or
hardware: the per-user config dir and every ``QSettings`` file point into a
throwaway folder, and any modal dialog a window tries to open is grabbed as a
"popup" shot and dismissed instead of blocking the run.

GLIDER has one theme. "light" and "dark" here are the *operating system's*
palette under GLIDER's stylesheet: anything the stylesheet does not cover
(an unstyled widget, a hard-coded colour, a matplotlib canvas) shows up as the
difference between the two.

Usage, from the repository root (Python 3.12)::

    PYTHONPATH=src python tools/screenshot_pack.py --out screenshots/before
    PYTHONPATH=src python tools/screenshot_pack.py --out shots --only review5 --sizes 1280x800

``--html`` (default on) writes ``index.html`` beside the PNGs, grouped by
review session, so the pack can be read as one page.
"""

from __future__ import annotations

import argparse
import asyncio
import html
import json
import os
import sys
import tempfile
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# Fixed DPI so the pack is the same on every machine that renders it.
os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "0")
os.environ.setdefault("QT_SCALE_FACTOR", "1")


#: Static Windows font files the stylesheets ask for (Segoe UI in every
#: weight, Consolas for measured values, Segoe UI Symbol for arrows and ticks).
_WINDOWS_FONTS = ("segoeui*.ttf", "seguisb*.ttf", "seguibl*.ttf", "seguisym.ttf", "consola*.ttf")


def setup_fonts(scratch: Path) -> None:
    """Point the offscreen platform at fonts it can draw.

    It has no font lookup of its own: without ``QT_QPA_FONTDIR`` every label
    is a row of empty boxes. On Windows the folder is a copy of just the
    static faces above, because given all of ``C:\\Windows\\Fonts`` a bold
    Segoe UI resolves to the *variable* ``SegUIVar.ttf``, which the offscreen
    renderer draws as boxes too: every title and heading came out blank.
    """
    if "QT_QPA_FONTDIR" in os.environ:
        return
    win = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    if win.is_dir():
        import shutil

        fonts = scratch / "fonts"
        fonts.mkdir(exist_ok=True)
        for pattern in _WINDOWS_FONTS:
            for f in win.glob(pattern):
                shutil.copy2(f, fonts / f.name)
        os.environ["QT_QPA_FONTDIR"] = str(fonts)
        return
    for d in (Path("/System/Library/Fonts"), Path("/usr/share/fonts")):
        if d.is_dir():
            os.environ["QT_QPA_FONTDIR"] = str(d)
            return


REPO = Path(__file__).resolve().parents[1]
EXAMPLES = REPO / "examples"
VIDEO = EXAMPLES / "assets" / "tiger.mp4"
EXPERIMENT = EXAMPLES / "box_new.glider"

#: Review sessions, in the order of the Linear sub-issues of LL-56.
REVIEWS: dict[str, str] = {
    "review1": "Review 1 · First launch (LL-58)",
    "review2": "Review 2 · Building an experiment (LL-59)",
    "review3": "Review 3 · Running an experiment, desktop (LL-60)",
    "review4": "Review 4 · Multi-Camera Recording (LL-61)",
    "review5": "Review 5 · Session Review (LL-62)",
    "review6": "Review 6 · Pose tools (LL-63)",
    "review7": "Review 7 · Behavior Analysis (LL-64)",
    "review8": "Review 8 · Pi Runner kiosk (LL-65)",
}

DESKTOP_SIZES = [(1280, 800), (1920, 1080)]
PI_SIZE = (800, 480)


@dataclass
class Shot:
    """One thing to draw.

    ``build`` returns the widget to grab. A *window* is resized to fill the
    screen size being rendered; a *dialog* keeps its own size, which is then
    checked against the screen so a dialog too big for a 13" laptop shows up
    in the report instead of being silently squeezed.
    """

    key: str
    review: str
    title: str
    build: Callable[[Ctx], object]
    kind: str = "window"  # "window" | "dialog"
    sizes: list[tuple[int, int]] | None = None  # None -> DESKTOP_SIZES
    note: str = ""


@dataclass
class Result:
    key: str
    review: str
    title: str
    variant: str
    size: str
    file: str | None
    natural: tuple[int, int] | None = None
    too_big: bool = False
    error: str | None = None
    popups: list[str] = field(default_factory=list)
    note: str = ""


class Ctx:
    """What a builder needs: the app, a core, a scratch folder, and cleanup."""

    def __init__(self, app, scratch: Path, size: tuple[int, int]):
        self.app = app
        self.scratch = scratch
        self.size = size
        self._cores: list[tuple[object, asyncio.AbstractEventLoop]] = []
        self.keep: list[object] = []
        self.first_launch = False

    def settings(self, name: str):
        from PySide6.QtCore import QSettings

        s = QSettings(
            str(self.scratch / f"{name}_{time.monotonic_ns()}.ini"), QSettings.Format.IniFormat
        )
        if self.first_launch:
            return s  # nothing seen yet: the window offers what it would on day one
        # Every one-time offer already "seen", so nothing pops up uninvited.
        for key in (
            "first_run/setup_complete",
            "first_run/tour_complete",
            "first_run/gpu_offered",
        ):
            s.setValue(key, True)
        return s

    def core(self):
        from glider.core.glider_core import GliderCore

        core = GliderCore()
        loop = asyncio.new_event_loop()
        self._cores.append((core, loop))
        asyncio.set_event_loop(loop)
        loop.run_until_complete(core.initialize())
        return core

    def main_window(self, *, runner: bool = False):
        from glider.gui.main_window import MainWindow
        from glider.gui.view_manager import ViewManager, ViewMode

        core = self.core()
        vm = ViewManager(self.app)
        vm.mode = ViewMode.RUNNER if runner else ViewMode.DESKTOP
        w = MainWindow(core, view_manager=vm, settings=self.settings(f"main_{id(core)}"))
        if runner:
            w.switch_to_runner()
        self.keep.append(w)
        return w

    def close(self) -> None:
        # Clean first, so closing a window never stops on "Save changes?".
        for core, _loop in self._cores:
            session = getattr(core, "session", None)
            if session is not None and hasattr(session, "_mark_clean"):
                session._mark_clean()
        for w in self.keep:
            try:
                w.close()
                w.deleteLater()
            except Exception as e:  # noqa: BLE001 - teardown is best effort
                print(f"  (closing {type(w).__name__}: {e})", file=sys.stderr)
        self.keep.clear()
        for core, loop in self._cores:
            try:
                loop.run_until_complete(core.shutdown())
            except Exception as e:  # noqa: BLE001
                print(f"  (core shutdown: {e})", file=sys.stderr)
            finally:
                loop.close()
        self._cores.clear()
        asyncio.set_event_loop(None)


def set_tours_done(done: bool) -> None:
    """Mark every walkthrough seen (or unseen) in the default QSettings.

    Seen for ordinary shots, so they show the screen rather than a tour scrim;
    unseen for the "first open" shots, which are there to capture the tour.
    """
    from PySide6.QtCore import QSettings

    from glider.gui.onboarding import tour

    s = QSettings()
    for name in dir(tour):
        if name.endswith("TOUR_COMPLETE_KEY"):
            s.setValue(getattr(tour, name), done)
    s.sync()


def first_open(build):
    """Wrap a builder so the window opens as it would the very first time."""

    def wrapped(ctx):
        set_tours_done(False)
        ctx.first_launch = True
        try:
            w = build(ctx)
            w.show()
            settle(ctx.app, 300)
            return w
        finally:
            set_tours_done(True)

    return wrapped


def first_frame():
    """The first frame of the example video, for dialogs that draw on one."""
    import cv2

    cap = cv2.VideoCapture(str(VIDEO))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"could not read a frame from {VIDEO}")
    return frame


# --------------------------------------------------------------------------- #
# Builders. Each returns a widget; any exception becomes a failed shot, never
# a failed run.
# --------------------------------------------------------------------------- #


def mw_landing(ctx):
    w = ctx.main_window()
    w._show_landing()
    return w


def mw_loaded(page: str):
    def build(ctx):
        w = ctx.main_window()
        if not w._load_experiment_path(str(EXPERIMENT)):
            raise RuntimeError(f"could not load {EXPERIMENT.name}")
        w._on_tab_selected(page)
        return w

    return build


def mw_empty(page: str):
    def build(ctx):
        w = ctx.main_window()
        w._on_landing_new()
        w._on_tab_selected(page)
        return w

    return build


def mw_runner(loaded: bool):
    def build(ctx):
        w = ctx.main_window(runner=True)
        if loaded and not w._load_experiment_path(str(EXPERIMENT)):
            raise RuntimeError(f"could not load {EXPERIMENT.name}")
        return w

    return build


def lab_setup(ctx):
    from glider.gui.dialogs.lab_setup_dialog import LabSetupDialog

    return LabSetupDialog()


def help_dialog(ctx):
    from glider.gui.dialogs.help_dialog import HelpDialog

    return HelpDialog()


def report_problem(ctx):
    from glider.gui.dialogs.report_problem_dialog import ReportProblemDialog

    return ReportProblemDialog(
        "Example: the run stopped on its own",
        "**What happened**\n\n...\n\n**GLIDER version**\n\n(filled in by the app)",
        open_url=lambda _u: True,
    )


def experiment_dialog(ctx):
    from glider.gui.dialogs.experiment_dialog import ExperimentDialog

    core = ctx.core()
    return ExperimentDialog(core.session)


def subject_dialog(ctx):
    from glider.gui.dialogs.subject_dialog import SubjectDialog

    return SubjectDialog()


def custom_device(ctx):
    from glider.gui.dialogs.custom_device_dialog import CustomDeviceDialog

    return CustomDeviceDialog()


def preset_fields(ctx):
    from glider.gui.dialogs.preset_fields_dialog import PresetFieldsDialog

    return PresetFieldsDialog([], name="My preset", ask_name=True)


def plugin_manager(ctx):
    from glider.gui.dialogs import plugin_manager_dialog as pm

    index = _empty_plugin_index()
    return pm.PluginManagerDialog(index, {}, glider_version="1.1.0")


def _empty_plugin_index():
    """An index with nothing in it: the dialog's own "no plugins" state."""
    import inspect

    from glider.gui.dialogs import plugin_manager_dialog as pm

    sig = inspect.signature(pm.PluginManagerDialog.__init__)
    ann = sig.parameters["index"].annotation
    mod = sys.modules[pm.__name__]
    cls = getattr(mod, ann if isinstance(ann, str) else ann.__name__, None)
    if cls is None:
        from glider.plugins import index as idx  # type: ignore[import-not-found]

        cls = idx.ResolvedIndex
    try:
        return cls(plugins=[])
    except TypeError:
        return cls([])


def camera_settings(ctx):
    from glider.gui.dialogs.camera_settings_dialog import CameraSettingsDialog

    return CameraSettingsDialog()


def zone_dialog(ctx):
    from glider.gui.dialogs.zone_dialog import ZoneDialog
    from glider.vision.zones import ZoneConfiguration

    return ZoneDialog(
        None, ZoneConfiguration(), frame=first_frame(), settings=ctx.settings("zones")
    )


def arena_dialog(ctx):
    from glider.gui.dialogs.arena_dialog import ArenaDialog

    return ArenaDialog(first_frame(), title="Arena")


def number_pad(ctx):
    from glider.gui.dialogs.number_pad_dialog import NumberPadDialog

    return NumberPadDialog("Duration (s)", value=60)


def multi_camera(ctx):
    from glider.gui.multi_camera.window import MultiCameraWindow

    core = ctx.core()
    w = MultiCameraWindow(
        core.multi_camera_manager,
        recorder=core.multi_video_recorder,
        base_settings=core.camera_manager.settings,
        session=lambda: core.session,
    )
    ctx.keep.append(w)
    return w


def session_review(loaded: bool):
    def build(ctx):
        from glider.gui.behavior.analysis_window import AnalysisWindow

        w = AnalysisWindow()
        ctx.keep.append(w)
        if loaded:
            w.open_path(VIDEO)
        return w

    return build


def protocol_dialog(ctx):
    from glider.gui.review.protocol_dialog import ProtocolDialog

    protocol_cls = _find_class("RetrievalProtocol")
    return ProtocolDialog(protocol_cls(), ["nose", "body_center", "tail_base"], ctx.scratch)


def time_bins(ctx):
    from glider.gui.review.time_bins_dialog import TimeBinsDialog

    return TimeBinsDialog(5.0, has_selection=True, per_sheet=False)


def animal_annotator(loaded: bool):
    def build(ctx):
        from glider.gui.animal_annotator.window import AnimalAnnotatorWindow

        w = AnimalAnnotatorWindow(settings=ctx.settings("annotator"))
        ctx.keep.append(w)
        if loaded:
            from glider.vision.training.project import StudioProject

            folder = ctx.scratch / f"annotator_{time.monotonic_ns()}"
            StudioProject.create(
                folder,
                "Example mouse",
                ["nose", "left_ear", "right_ear", "body_center", "tail_base"],
            )
            w.open_project(folder, quiet=True)
        return w

    return build


def new_project(ctx):
    from glider.gui.animal_annotator.window import NewProjectDialog

    return NewProjectDialog(ctx.scratch)


def skeleton_editor(ctx):
    from glider.gui.animal_annotator.skeleton_editor import SkeletonEditorDialog

    return SkeletonEditorDialog()


def _studio_project(ctx):
    from glider.vision.training.project import StudioProject

    return StudioProject.create(
        ctx.scratch / f"project_{time.monotonic_ns()}", "Example", ["nose", "body_center"]
    )


def add_images(ctx):
    from glider.gui.animal_annotator.add_images import AddImagesDialog

    return AddImagesDialog(_studio_project(ctx))


def train_dialog(ctx):
    from glider.gui.animal_annotator.train_dialog import TrainDialog

    return TrainDialog(_studio_project(ctx))


def pose_batch(loaded: bool):
    def build(ctx):
        from glider.gui.pose_batch.window import PoseBatchWindow

        w = PoseBatchWindow()
        ctx.keep.append(w)
        if loaded:
            w._add_paths([VIDEO])  # what the Add videos button calls
        return w

    return build


def behavior_window(ctx):
    from glider.gui.behavior.window import BehaviorAnalysisWindow

    w = BehaviorAnalysisWindow()
    ctx.keep.append(w)
    return w


def behavior_tab(index: int):
    def build(ctx):
        from PySide6.QtWidgets import QTabWidget

        w = behavior_window(ctx)
        tabs = w.findChild(QTabWidget)
        if tabs is None:
            raise RuntimeError("no step tabs found")
        tabs.setCurrentIndex(index)
        return w

    return build


def keypoint_editor(ctx):
    from glider.gui.behavior.keypoint_editor import KeypointEditorDialog

    return KeypointEditorDialog()


def lgbm_advanced(ctx):
    from glider.gui.behavior.window import LgbmAdvancedDialog

    return LgbmAdvancedDialog()


def _find_class(name: str):
    """Find a class by name anywhere under ``glider`` that is already imported
    or importable from its usual modules. Used where a dialog takes a plain
    data object whose home module is an implementation detail."""
    import importlib
    import pkgutil

    import glider

    for mod in list(sys.modules.values()):
        if getattr(mod, "__name__", "").startswith("glider") and hasattr(mod, name):
            return getattr(mod, name)
    for info in pkgutil.walk_packages(glider.__path__, "glider."):
        if ".gui." in info.name or info.name.endswith("__main__"):
            continue
        try:
            mod = importlib.import_module(info.name)
        except Exception:  # noqa: BLE001
            continue
        if hasattr(mod, name):
            return getattr(mod, name)
    raise LookupError(name)


SHOTS: list[Shot] = [
    # Review 1 -- first launch
    Shot("landing", "review1", "Landing page", mw_landing),
    Shot("lab_setup", "review1", "Lab Setup", lab_setup, "dialog"),
    Shot("help", "review1", "Help", help_dialog, "dialog"),
    Shot("report_problem", "review1", "Help → Report a problem", report_problem, "dialog"),
    # Review 2 -- building
    Shot("experiment_empty", "review2", "Experiment tab · new", mw_empty("experiment")),
    Shot("experiment_loaded", "review2", "Experiment tab · example", mw_loaded("experiment")),
    Shot("builder_empty", "review2", "Dashboard (node graph) · new", mw_empty("dashboard")),
    Shot("builder_loaded", "review2", "Dashboard (node graph) · example", mw_loaded("dashboard")),
    Shot("tools", "review2", "Tools tab", mw_loaded("tools")),
    Shot("experiment_dialog", "review2", "Experiment form", experiment_dialog, "dialog"),
    Shot("subject", "review2", "Subject", subject_dialog, "dialog"),
    Shot("custom_device", "review2", "Custom device", custom_device, "dialog"),
    Shot("preset_fields", "review2", "Save as preset", preset_fields, "dialog"),
    Shot("plugins", "review2", "Plugins", plugin_manager, "dialog"),
    # Review 3 -- running (desktop)
    Shot("run_empty", "review3", "Run tab · new", mw_empty("run")),
    Shot("run_loaded", "review3", "Run tab · example", mw_loaded("run")),
    Shot("camera_settings", "review3", "Camera settings", camera_settings, "dialog"),
    Shot("zones", "review3", "Zones", zone_dialog, "dialog"),
    Shot("arena", "review3", "Arena", arena_dialog, "dialog"),
    Shot("number_pad", "review3", "Number pad", number_pad, "dialog"),
    # Review 4 -- multi-camera
    Shot(
        "multi_camera",
        "review4",
        "Multi-Camera Recording · no cameras",
        multi_camera,
        note="No cameras exist offscreen, so this is the empty state only.",
    ),
    # Review 5 -- session review
    Shot(
        "session_review_first",
        "review5",
        "Session Review · first open (tour)",
        first_open(session_review(False)),
    ),
    Shot("session_review_empty", "review5", "Session Review · empty", session_review(False)),
    Shot("session_review_video", "review5", "Session Review · bare video", session_review(True)),
    Shot("protocol", "review5", "Protocol (Pup Retrieval)", protocol_dialog, "dialog"),
    Shot("time_bins", "review5", "Time bins", time_bins, "dialog"),
    # Review 6 -- pose tools
    Shot("annotator_empty", "review6", "Animal Annotator · empty", animal_annotator(False)),
    Shot("annotator_project", "review6", "Animal Annotator · new project", animal_annotator(True)),
    Shot("new_project", "review6", "New project", new_project, "dialog"),
    Shot("skeleton_editor", "review6", "Skeleton editor", skeleton_editor, "dialog"),
    Shot("add_images", "review6", "Add images", add_images, "dialog"),
    Shot("train", "review6", "Train model", train_dialog, "dialog"),
    Shot("pose_batch_empty", "review6", "Batch Pose · empty", pose_batch(False)),
    Shot("pose_batch_video", "review6", "Batch Pose · one video", pose_batch(True)),
    # Review 7 -- behavior analysis
    Shot("behavior_annotate", "review7", "Behavior Analysis · Annotate", behavior_tab(0)),
    Shot("behavior_train", "review7", "Behavior Analysis · Train", behavior_tab(1)),
    Shot("behavior_review", "review7", "Behavior Analysis · Review", behavior_tab(2)),
    Shot("behavior_apply", "review7", "Behavior Analysis · Apply", behavior_tab(3)),
    Shot("keypoint_editor", "review7", "Keypoint editor", keypoint_editor, "dialog"),
    Shot("lgbm", "review7", "LightGBM settings", lgbm_advanced, "dialog"),
    # Review 8 -- Pi runner
    Shot("pi_empty", "review8", "Pi runner · nothing loaded", mw_runner(False), sizes=[PI_SIZE]),
    Shot("pi_loaded", "review8", "Pi runner · example", mw_runner(True), sizes=[PI_SIZE]),
]


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #


class PopupCatcher:
    """Grab any modal a window opens while being built, instead of blocking.

    Offscreen, ``exec()`` would wait forever for a click that never comes.
    """

    def __init__(self):
        self.current: list[tuple[str, object]] = []

    def install(self) -> None:
        from PySide6.QtWidgets import QDialog, QMessageBox

        catcher = self

        def fake_exec(dialog, *_a, **_k):
            dialog.adjustSize()
            catcher.current.append((type(dialog).__name__, dialog.grab()))
            return int(QDialog.DialogCode.Rejected)

        QDialog.exec = fake_exec  # type: ignore[method-assign]

        def fake_box(kind):
            def box(parent, title, text, *_a, **_k):
                m = QMessageBox(parent)
                m.setWindowTitle(title)
                m.setText(text)
                m.adjustSize()
                catcher.current.append((f"QMessageBox.{kind}: {title}", m.grab()))
                return QMessageBox.StandardButton.Cancel

            return staticmethod(box)

        for kind in ("information", "warning", "critical", "question"):
            setattr(QMessageBox, kind, fake_box(kind))

    def take(self):
        out, self.current = self.current, []
        return out


def settle(app, ms: int = 150) -> None:
    """Let queued layout, timers and deferred paints run."""
    from PySide6.QtCore import QEventLoop

    end = time.monotonic() + ms / 1000
    while time.monotonic() < end:
        app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
        time.sleep(0.005)


def apply_variant(app, variant: str) -> None:
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor, QPalette

    hints = app.styleHints()
    scheme = Qt.ColorScheme.Dark if variant == "dark" else Qt.ColorScheme.Light
    if hasattr(hints, "setColorScheme"):
        hints.setColorScheme(scheme)
    pal = app.style().standardPalette()
    if variant == "dark":
        # What Windows 11 in dark mode hands an unstyled Qt widget.
        roles = {
            QPalette.ColorRole.Window: "#202020",
            QPalette.ColorRole.WindowText: "#ffffff",
            QPalette.ColorRole.Base: "#1c1c1c",
            QPalette.ColorRole.AlternateBase: "#2b2b2b",
            QPalette.ColorRole.Text: "#ffffff",
            QPalette.ColorRole.Button: "#2d2d2d",
            QPalette.ColorRole.ButtonText: "#ffffff",
            QPalette.ColorRole.ToolTipBase: "#2b2b2b",
            QPalette.ColorRole.ToolTipText: "#ffffff",
            QPalette.ColorRole.PlaceholderText: "#9d9d9d",
        }
        for role, colour in roles.items():
            pal.setColor(role, QColor(colour))
    app.setPalette(pal)


def render(shot: Shot, ctx: Ctx, out: Path, variant: str, catcher: PopupCatcher) -> Result:
    w, h = ctx.size
    size = f"{w}x{h}"
    rel = Path(variant) / size / shot.review / f"{shot.key}.png"
    res = Result(shot.key, shot.review, shot.title, variant, size, None, note=shot.note)
    try:
        widget = shot.build(ctx)
        if shot.kind == "window":
            widget.resize(w, h)
            widget.show()
            settle(ctx.app, 50)
            # A window whose minimum size is bigger than the screen ignores
            # the resize; on a real laptop it would run off the edge.
            got = widget.size()
            if got.width() > w or got.height() > h:
                res.natural = (got.width(), got.height())
                res.too_big = True
        else:
            widget.show()
            widget.adjustSize()
            hint = widget.sizeHint()
            nat = widget.size().expandedTo(hint)
            res.natural = (nat.width(), nat.height())
            res.too_big = nat.width() > w or nat.height() > h
            if res.too_big:
                widget.resize(min(nat.width(), w), min(nat.height(), h))
        settle(ctx.app)
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        if not widget.grab().save(str(out / rel)):
            raise RuntimeError("grab() could not be saved")
        res.file = rel.as_posix()
        if shot.kind == "dialog":
            widget.close()
    except Exception as e:  # noqa: BLE001 - one bad shot must not end the pack
        res.error = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    for i, (name, pix) in enumerate(catcher.take()):
        prel = rel.with_name(f"{shot.key}__popup{i}.png")
        (out / prel).parent.mkdir(parents=True, exist_ok=True)
        pix.save(str(out / prel))
        res.popups.append(f"{name}|{prel.as_posix()}")
    return res


def write_html(out: Path, results: list[Result], variants: list[str], started: str) -> Path:
    from itertools import groupby

    e = html.escape
    by_key: dict[str, list[Result]] = {}
    for r in results:
        by_key.setdefault(r.key, []).append(r)
    rows = []
    for review, items in groupby(SHOTS, key=lambda s: s.review):
        items = [s for s in items if s.key in by_key]
        if not items:
            continue
        rows.append(f'<section id="{review}"><h2>{e(REVIEWS[review])}</h2>')
        for s in items:
            rs = by_key[s.key]
            flags = []
            big = sorted({f"{r.size}" for r in rs if r.too_big})
            if big:
                nat = next(r.natural for r in rs if r.too_big)
                flags.append(
                    f"<span class=flag>bigger than {', '.join(big)} ({nat[0]}×{nat[1]})</span>"
                )
            errs = sorted({r.error for r in rs if r.error})
            for err in errs:
                flags.append(f"<span class='flag err'>did not render: {e(err)}</span>")
            if any(r.popups for r in rs):
                flags.append("<span class=flag>opened a dialog while loading</span>")
            note = f"<p class=note>{e(s.note)}</p>" if s.note else ""
            rows.append(f"<article><h3>{e(s.title)}</h3>{''.join(flags)}{note}<div class=grid>")
            for r in sorted(rs, key=lambda r: (r.size, variants.index(r.variant))):
                if r.file:
                    rows.append(
                        f'<figure><a href="{e(r.file)}"><img loading=lazy src="{e(r.file)}" alt="{e(s.title)}, {r.variant}, {r.size}"></a>'
                        f"<figcaption>OS {r.variant} · {r.size}</figcaption></figure>"
                    )
                for p in r.popups:
                    name, f = p.split("|", 1)
                    rows.append(
                        f'<figure><a href="{e(f)}"><img loading=lazy src="{e(f)}" alt="{e(name)}"></a>'
                        f"<figcaption>popup: {e(name)} · OS {r.variant} · {r.size}</figcaption></figure>"
                    )
            rows.append("</div></article>")
        rows.append("</section>")
    toc = "".join(
        f'<a href="#{k}">{e(v)}</a>'
        for k, v in REVIEWS.items()
        if any(r.review == k for r in results)
    )
    n_ok = sum(1 for r in results if r.file)
    n_err = sum(1 for r in results if r.error)
    doc = f"""<!DOCTYPE html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>GLIDER screenshot pack</title>
<meta name="claude:search" content="A gallery of screenshots of every window and dialog in the GLIDER desktop app, grouped by review session. Each screen is shown under an OS light and OS dark palette at laptop and full-HD sizes, with flags for dialogs too big for the screen. Used as the before set for a screen-by-screen UI review.">
<style>
:root{{color-scheme:light dark;--fg:light-dark(#1d2330,#e6e9ef);--bg:light-dark(#f6f7f9,#12151b);--card:light-dark(#fff,#1b1f27);--line:light-dark(#dde1e7,#2c323d);--mute:light-dark(#5b6576,#9aa3b2);--warn:light-dark(#8a5a00,#ffcf70);--warnbg:light-dark(#fff3d6,#3a2e12);--err:light-dark(#a3242a,#ff9a9f);--errbg:light-dark(#fde5e6,#3b1a1d)}}
:root[data-theme=light]{{color-scheme:light}}:root[data-theme=dark]{{color-scheme:dark}}
*{{box-sizing:border-box;min-width:0}}
body{{margin:0;font:15px/1.5 system-ui,sans-serif;color:var(--fg);background:var(--bg);overflow-x:clip}}
@media(max-width:600px){{header,nav,section{{padding-inline:14px}}.grid{{grid-template-columns:minmax(0,1fr)}}}}
header{{padding:24px 32px 8px}} h1{{margin:0 0 4px;font-size:24px}} header p{{margin:0;color:var(--mute)}}
nav{{position:sticky;top:0;background:var(--bg);padding:10px 32px;border-bottom:1px solid var(--line);display:flex;flex-wrap:wrap;gap:6px 16px;z-index:1}}
nav a{{color:inherit;text-decoration:none;font-size:14px}} nav a:hover{{text-decoration:underline}}
section{{padding:8px 32px 24px}} h2{{font-size:20px;margin:24px 0 8px}}
article{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 16px;margin:12px 0}}
h3{{margin:0 0 6px;font-size:16px}} .note{{margin:4px 0;color:var(--mute);font-size:14px}}
.flag{{display:inline-block;margin:0 8px 6px 0;padding:1px 8px;border-radius:4px;font-size:13px;background:var(--warnbg);color:var(--warn)}}
.flag.err{{background:var(--errbg);color:var(--err)}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(300px,100%),1fr));gap:12px}}
figure{{margin:0}} img{{width:100%;height:auto;border:1px solid var(--line);border-radius:4px;display:block}}
figcaption{{font-size:13px;color:var(--mute);margin-top:4px}}
</style>
<header><h1>GLIDER screenshot pack</h1>
<p>Rendered {e(started)} · {n_ok} images · {n_err} failed · regenerate with <code>tools/screenshot_pack.py</code>.
"OS light / OS dark" is the system palette under GLIDER's own stylesheet; the two differ only where the stylesheet doesn't reach.</p></header>
<nav>{toc}</nav>
{''.join(rows)}
</html>"""
    path = out / "index.html"
    path.write_text(doc, encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", type=Path, default=REPO / "screenshots")
    ap.add_argument(
        "--only", nargs="*", default=None, help="review ids (review1..review8) or shot keys"
    )
    ap.add_argument("--variants", nargs="*", default=["dark", "light"], choices=["dark", "light"])
    ap.add_argument("--sizes", nargs="*", default=None, help="e.g. 1280x800 (desktop shots only)")
    ap.add_argument("--no-html", action="store_true")
    ap.add_argument("--html-only", action="store_true", help="rebuild index.html from index.json")
    args = ap.parse_args(argv)

    if args.html_only:
        out = args.out.resolve()
        results = [
            Result(**r) for r in json.loads((out / "index.json").read_text(encoding="utf-8"))
        ]
        variants = list(dict.fromkeys(r.variant for r in results))
        stamp = time.strftime(
            "%Y-%m-%d %H:%M", time.localtime((out / "index.json").stat().st_mtime)
        )
        print("wrote", write_html(out, results, variants, stamp))
        return 0

    scratch = Path(tempfile.mkdtemp(prefix="glider_shots_"))
    # A throwaway home before GLIDER or Qt is imported: GLIDER keeps its lab
    # vocabulary, device library and config under ~/.glider, and the pack must
    # neither show the developer's own entries nor write next to them.
    home = scratch / "home"
    for sub in ("", "AppData/Roaming", "AppData/Local"):
        (home / sub).mkdir(parents=True, exist_ok=True)
    os.environ.update(
        HOME=str(home),
        USERPROFILE=str(home),
        APPDATA=str(home / "AppData/Roaming"),
        LOCALAPPDATA=str(home / "AppData/Local"),
        XDG_CONFIG_HOME=str(home / ".config"),
        XDG_DATA_HOME=str(home / ".local/share"),
    )
    from PySide6.QtCore import QCoreApplication, QSettings, QStandardPaths

    QStandardPaths.setTestModeEnabled(True)  # Documents etc. under the fake home
    setup_fonts(scratch)  # before the QApplication reads QT_QPA_FONTDIR

    # Before anything can read QSettings: never the developer's real ones.
    QCoreApplication.setOrganizationName("GLIDER-screenshot-pack")
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(
        QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(scratch / "qsettings")
    )

    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(sys.argv[:1])
    if sys.platform == "win32":
        from PySide6.QtGui import QFont

        app.setFont(QFont("Segoe UI", 9))  # what a real Windows launch gets

    from glider.core.config import get_config
    from glider.gui.styles import get_desktop_stylesheet, get_touch_stylesheet

    get_config().paths.user_config_dir = scratch / "config"
    (scratch / "config").mkdir()

    catcher = PopupCatcher()
    catcher.install()
    set_tours_done(True)

    sizes = DESKTOP_SIZES
    if args.sizes:
        sizes = [tuple(int(v) for v in s.lower().split("x")) for s in args.sizes]

    shots = [s for s in SHOTS if not args.only or s.review in args.only or s.key in args.only]
    out: Path = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    started = time.strftime("%Y-%m-%d %H:%M")
    results: list[Result] = []
    for variant in args.variants:
        apply_variant(app, variant)
        for shot in shots:
            sheet = get_touch_stylesheet() if shot.review == "review8" else get_desktop_stylesheet()
            app.setStyleSheet(sheet)
            for size in shot.sizes or sizes:
                ctx = Ctx(app, scratch, size)
                try:
                    r = render(shot, ctx, out, variant, catcher)
                finally:
                    ctx.close()
                    settle(app, 30)
                results.append(r)
                status = "ok" if r.file else f"FAILED {r.error}"
                flag = " (bigger than screen)" if r.too_big else ""
                print(f"[{variant} {r.size}] {shot.review}/{shot.key}: {status}{flag}", flush=True)

    (out / "index.json").write_text(
        json.dumps([r.__dict__ for r in results], indent=1, default=list), encoding="utf-8"
    )
    if not args.no_html:
        print("wrote", write_html(out, results, args.variants, started))
    failed = [r for r in results if r.error]
    print(f"{len(results) - len(failed)} rendered, {len(failed)} failed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

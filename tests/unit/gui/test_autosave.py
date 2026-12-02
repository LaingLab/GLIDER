"""Autosave and crash recovery (LL-44).

Every recovery dir here is a tmp path: the Autosaver ones are passed one, and
the windows from ``main_window_factory`` resolve theirs from the config dir the
package conftest points at ``tmp_path``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QApplication, QMessageBox

from glider.core.experiment_session import ExperimentSession
from glider.gui import autosave
from glider.gui.autosave import Autosaver, RecoveryFile, find_recovery_files, recovery_key

pytestmark = pytest.mark.usefixtures("qtbot")


def _core(session: ExperimentSession | None = None):
    return types.SimpleNamespace(session=session or ExperimentSession(), cv_processor=None)


def _dirty(session: ExperimentSession, name: str = "Edited") -> ExperimentSession:
    session.name = name  # goes through _mark_dirty
    return session


def _recovery_files(folder: Path) -> list[Path]:
    return sorted(folder.glob(f"*{autosave.SUFFIX}")) if folder.exists() else []


def _write_recovery(folder: Path, *, original: str | None, name: str, pid: int = 0) -> Path:
    """A recovery file as a crashed GLIDER (no longer running) would leave it."""
    session = ExperimentSession()
    session.name = name
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{recovery_key(original, pid=pid or 1)}{autosave.SUFFIX}"
    path.write_text(
        json.dumps(
            {
                "format": autosave.FORMAT,
                "version": autosave.VERSION,
                "original_path": original,
                "name": name,
                "saved_at": datetime.now().isoformat(),
                "pid": pid,
                "session": session.to_dict(),
            }
        ),
        encoding="utf-8",
    )
    return path


# --- Autosaver --------------------------------------------------------------


def test_clean_session_writes_nothing(tmp_path):
    saver = Autosaver(_core(), recovery_dir=tmp_path)
    saver.tick()
    assert _recovery_files(tmp_path) == []


def test_dirty_untitled_session_is_saved_keyed_by_process(tmp_path):
    core = _core()
    _dirty(core.session, "Untitled work")
    saver = Autosaver(core, recovery_dir=tmp_path / "recovery")
    saver.tick()

    (path,) = _recovery_files(tmp_path / "recovery")
    assert path.name == f"untitled-{os.getpid()}{autosave.SUFFIX}"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["format"] == autosave.FORMAT
    assert data["original_path"] is None
    assert data["pid"] == os.getpid()
    assert ExperimentSession.from_dict(data["session"]).name == "Untitled work"
    assert core.session.is_dirty, "an autosave is not a save"


def test_named_session_never_touches_the_users_file(tmp_path):
    original = tmp_path / "exp.glider"
    session = ExperimentSession()
    session.name = "On disk"
    session.save(str(original))
    before = original.read_bytes()

    _dirty(session, "Edited")
    saver = Autosaver(_core(session), recovery_dir=tmp_path / "recovery")
    saver.tick()

    assert original.read_bytes() == before
    (path,) = _recovery_files(tmp_path / "recovery")
    assert path.name == f"{recovery_key(str(original))}{autosave.SUFFIX}"
    assert path.name.startswith("exp-")
    assert RecoveryFile.read(path).original_path == str(original)


def test_key_is_stable_per_path_and_distinct_between_paths(tmp_path):
    a, b = str(tmp_path / "a" / "exp.glider"), str(tmp_path / "b" / "exp.glider")
    assert recovery_key(a) == recovery_key(a)
    assert recovery_key(a) != recovery_key(b)
    assert recovery_key(None, pid=42) == "untitled-42"


def test_unchanged_session_is_not_rewritten(tmp_path, monkeypatch):
    core = _core()
    _dirty(core.session)
    writes = []
    real = autosave.atomic_write_text
    monkeypatch.setattr(autosave, "atomic_write_text", lambda p, t: (writes.append(p), real(p, t)))
    saver = Autosaver(core, recovery_dir=tmp_path)
    saver.tick()
    saver.tick()
    assert len(writes) == 1
    _dirty(core.session, "Again")
    saver.tick()
    assert len(writes) == 2


def test_saving_as_moves_the_recovery_file(tmp_path):
    core = _core()
    _dirty(core.session)
    saver = Autosaver(core, recovery_dir=tmp_path / "recovery")
    saver.tick()
    (untitled,) = _recovery_files(tmp_path / "recovery")

    core.session.attach_file(str(tmp_path / "named.glider"))
    _dirty(core.session, "Named now")
    saver.tick()
    (named,) = _recovery_files(tmp_path / "recovery")
    assert named != untitled
    assert not untitled.exists()


def test_clean_again_deletes_the_recovery_file(tmp_path):
    core = _core()
    _dirty(core.session)
    saver = Autosaver(core, recovery_dir=tmp_path)
    saver.tick()
    assert _recovery_files(tmp_path)
    core.session.save(str(tmp_path / "saved.glider"))
    saver.tick()
    assert _recovery_files(tmp_path) == []


def test_live_run_skips_the_write(tmp_path):
    core = _core()
    _dirty(core.session)
    live = [True]
    saver = Autosaver(core, recovery_dir=tmp_path, is_live=lambda: live[0])
    saver.tick()
    assert _recovery_files(tmp_path) == []
    live[0] = False
    saver.tick()
    assert len(_recovery_files(tmp_path)) == 1


def test_disabled_skips_the_write(tmp_path):
    core = _core()
    _dirty(core.session)
    Autosaver(core, recovery_dir=tmp_path, enabled=lambda: False).tick()
    assert _recovery_files(tmp_path) == []


def test_failed_write_does_not_raise(tmp_path, monkeypatch):
    core = _core()
    _dirty(core.session)

    def _boom(*_a):
        raise OSError("disk full")

    monkeypatch.setattr(autosave, "atomic_write_text", _boom)
    saver = Autosaver(core, recovery_dir=tmp_path)
    assert saver.save_now() is None
    assert saver.current_file is None


def test_vision_block_is_overlaid_without_dirtying(tmp_path):
    session = _dirty(ExperimentSession())
    settings = types.SimpleNamespace(to_dict=lambda: {"model": "yolo"})
    core = types.SimpleNamespace(
        session=session, cv_processor=types.SimpleNamespace(settings=settings)
    )
    stamp = session.metadata.modified_at
    path = Autosaver(core, recovery_dir=tmp_path).save_now()
    assert json.loads(path.read_text(encoding="utf-8"))["session"]["vision"] == {"model": "yolo"}
    assert session.metadata.modified_at == stamp


def test_timer_interval_is_injectable(tmp_path, qtbot):
    core = _core()
    _dirty(core.session)
    saver = Autosaver(core, recovery_dir=tmp_path, interval_ms=20)
    assert saver.interval_ms == 20
    saver.start()
    try:
        qtbot.waitUntil(lambda: bool(_recovery_files(tmp_path)), timeout=2000)
    finally:
        saver.stop()


def test_save_and_snapshot_cost_is_small(tmp_path):
    """Measured rather than assumed: a 60-node graph saves well inside a frame."""
    import time

    from glider.core.experiment_session import NodeConfig

    session = ExperimentSession()
    for i in range(60):
        session.add_node(NodeConfig(id=f"n{i}", node_type="Delay", position=(i, i)))
    saver = Autosaver(_core(session), recovery_dir=tmp_path)
    start = time.perf_counter()
    for i in range(5):
        session.name = f"edit {i}"
        assert saver.save_now() is not None
    per_save = (time.perf_counter() - start) / 5
    assert per_save < 0.25, per_save


# --- Finding recovery files ---------------------------------------------------


def test_pid_alive():
    assert autosave._pid_alive(os.getpid())
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    assert not autosave._pid_alive(proc.pid)
    assert not autosave._pid_alive(0)


def test_find_skips_files_owned_by_a_running_glider(tmp_path, monkeypatch):
    dead = _write_recovery(tmp_path, original=None, name="crashed", pid=111)
    _write_recovery(tmp_path, original=str(tmp_path / "x.glider"), name="open", pid=222)
    monkeypatch.setattr(autosave, "_pid_alive", lambda pid: pid == 222)
    assert [r.path for r in find_recovery_files(tmp_path)] == [dead]


def test_find_skips_unreadable_files_and_sorts_newest_first(tmp_path):
    old = _write_recovery(tmp_path, original=str(tmp_path / "old.glider"), name="old")
    data = json.loads(old.read_text(encoding="utf-8"))
    data["saved_at"] = (datetime.now() - timedelta(hours=1)).isoformat()
    old.write_text(json.dumps(data), encoding="utf-8")
    new = _write_recovery(tmp_path, original=None, name="new")
    (tmp_path / f"junk{autosave.SUFFIX}").write_text("{not json", encoding="utf-8")
    assert [r.path for r in find_recovery_files(tmp_path)] == [new, old]


def test_find_in_missing_dir_is_empty(tmp_path):
    assert find_recovery_files(tmp_path / "nope") == []


def test_load_session_ties_it_to_the_original_path(tmp_path):
    original = str(tmp_path / "exp.glider")
    rec = RecoveryFile.read(_write_recovery(tmp_path, original=original, name="Mine"))
    session = rec.load_session()
    assert session.name == "Mine"
    assert session.file_path == original


def test_describe_says_what_and_when(tmp_path):
    original = tmp_path / "exp.glider"
    original.write_text("{}", encoding="utf-8")
    rec = RecoveryFile.read(_write_recovery(tmp_path, original=str(original), name="Mine"))
    text = autosave.describe(rec)
    assert '"Mine"' in text
    assert rec.saved_at.strftime("%Y-%m-%d %H:%M") in text
    assert str(original) in text
    assert "changed after" not in text

    later = rec.saved_at.timestamp() + 60
    os.utime(original, (later, later))
    assert "changed after" in autosave.describe(rec)
    original.unlink()
    assert "no longer exists" in autosave.describe(rec)

    untitled = RecoveryFile.read(_write_recovery(tmp_path, original=None, name=""))
    assert "untitled experiment" in autosave.describe(untitled)


# --- MainWindow ----------------------------------------------------------------


def _recovery_dir(tmp_path: Path) -> Path:
    # main_window_factory windows: config dir is tmp_path (package conftest).
    return tmp_path / "recovery"


def _settled(w):
    """Let the launch-time timers (lab setup, recovery offer) run before a test
    writes a recovery file, so the real modal prompt cannot come up."""
    QApplication.processEvents()
    return w


def test_window_recovery_dir_is_isolated(main_window_factory, tmp_path):
    w = _settled(main_window_factory())
    assert w._autosave.recovery_dir == _recovery_dir(tmp_path)
    assert w._autosave.interval_ms == autosave.DEFAULT_INTERVAL_MS


def test_window_accepts_injected_dir_and_interval(main_window_factory, tmp_path, qtbot):
    folder = tmp_path / "elsewhere"
    w = _settled(main_window_factory(recovery_dir=folder, autosave_interval_ms=20))
    assert w._autosave.recovery_dir == folder
    assert w._autosave.interval_ms == 20
    _dirty(w.core.session)
    qtbot.waitUntil(lambda: bool(_recovery_files(folder)), timeout=2000)


def test_window_save_deletes_the_recovery_file(main_window_factory, tmp_path):
    w = _settled(main_window_factory())
    session = w.core.session
    _dirty(session)
    w._autosave.tick()
    assert len(_recovery_files(_recovery_dir(tmp_path))) == 1

    session.attach_file(str(tmp_path / "saved.glider"))
    assert w._on_save()
    assert _recovery_files(_recovery_dir(tmp_path)) == []


def test_window_new_after_dont_save_deletes_the_recovery_file(
    main_window_factory, tmp_path, monkeypatch
):
    w = _settled(main_window_factory())
    _dirty(w.core.session)
    w._autosave.tick()
    assert _recovery_files(_recovery_dir(tmp_path))
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Discard)
    assert w._on_new()
    assert _recovery_files(_recovery_dir(tmp_path)) == []


def test_window_restore_opens_dirty_on_the_original_without_writing_it(
    main_window_factory, tmp_path
):
    w = _settled(main_window_factory())
    original = tmp_path / "exp.glider"
    on_disk = ExperimentSession()
    on_disk.name = "Saved version"
    on_disk.save(str(original))
    before = original.read_bytes()
    rec_path = _write_recovery(
        _recovery_dir(tmp_path), original=str(original), name="Crashed version"
    )

    asked = []
    w._ask_restore = lambda rec: (asked.append(rec), autosave.RESTORE)[1]
    assert w.offer_crash_recovery()

    assert [r.path for r in asked] == [rec_path]
    session = w.core.session
    assert session.name == "Crashed version"
    assert session.is_dirty
    assert session.file_path == str(original)
    assert original.read_bytes() == before
    assert w.isWindowModified()
    # Kept until the work is saved or dropped, and taken over by this process.
    assert rec_path.exists()
    assert w._autosave.current_file == rec_path
    assert not w.is_on_landing()


def test_window_restore_untitled(main_window_factory, tmp_path):
    w = _settled(main_window_factory())
    _write_recovery(_recovery_dir(tmp_path), original=None, name="Never saved")
    w._ask_restore = lambda rec: autosave.RESTORE
    assert w.offer_crash_recovery()
    assert w.core.session.name == "Never saved"
    assert w.core.session.file_path is None
    assert w.core.session.is_dirty


def test_window_decline_discards_and_offers_the_next(main_window_factory, tmp_path):
    w = _settled(main_window_factory())
    first = _write_recovery(_recovery_dir(tmp_path), original=None, name="a")
    second = _write_recovery(_recovery_dir(tmp_path), original=str(tmp_path / "b.glider"), name="b")
    answers = []

    def _ask(rec):
        answers.append(rec.path)
        return autosave.DISCARD

    w._ask_restore = _ask
    assert not w.offer_crash_recovery()
    assert sorted(answers) == sorted([first, second])
    assert _recovery_files(_recovery_dir(tmp_path)) == []
    assert not w.core.session.is_dirty


def test_window_not_now_keeps_the_file(main_window_factory, tmp_path):
    w = _settled(main_window_factory())
    path = _write_recovery(_recovery_dir(tmp_path), original=None, name="later")
    w._ask_restore = lambda rec: autosave.LATER
    assert not w.offer_crash_recovery()
    assert path.exists()


def test_runner_kiosk_skips_the_prompt(main_window_factory, tmp_path):
    w = _settled(main_window_factory(desktop_mode=False))
    path = _write_recovery(_recovery_dir(tmp_path), original=None, name="kiosk")

    def _never(_rec):
        raise AssertionError("prompted on the kiosk")

    w._ask_restore = _never
    assert not w.offer_crash_recovery()
    assert path.exists()


def test_runner_kiosk_does_not_autosave(main_window_factory, tmp_path):
    w = _settled(main_window_factory(desktop_mode=False))
    _dirty(w.core.session)
    w._autosave.tick()
    assert _recovery_files(_recovery_dir(tmp_path)) == []


def test_clean_exit_deletes_the_recovery_file(tmp_path):
    """closeEvent, past the save prompt, drops this process's recovery copy."""
    from glider.gui.main_window import MainWindow

    core = _core()
    _dirty(core.session)
    saver = Autosaver(core, recovery_dir=tmp_path)
    saver.save_now()
    assert _recovery_files(tmp_path)

    async def _shutdown():
        return None

    w = MainWindow.__new__(MainWindow)
    w._check_save = lambda: True  # Saved, or Don't Save
    w._autosave = saver
    w._device_control_panel = None
    w._builder_view = None
    w._camera_panel = None
    w._pending_tasks = set()
    w._core = types.SimpleNamespace(shutdown=_shutdown)
    event = QCloseEvent()
    MainWindow.closeEvent(w, event)
    assert event.isAccepted()
    assert _recovery_files(tmp_path) == []


def test_cancelled_close_keeps_the_recovery_file(tmp_path):
    from glider.gui.main_window import MainWindow

    core = _core()
    _dirty(core.session)
    saver = Autosaver(core, recovery_dir=tmp_path)
    saver.save_now()

    w = MainWindow.__new__(MainWindow)
    w._check_save = lambda: False
    w._autosave = saver
    event = QCloseEvent()
    MainWindow.closeEvent(w, event)
    assert not event.isAccepted()
    assert _recovery_files(tmp_path)

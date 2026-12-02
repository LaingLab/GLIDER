"""The Pi kiosk in the window: boot load, cut-off banner, USB sticks (LL-67/68)."""

from __future__ import annotations

from pathlib import Path

import pytest

from glider.core.experiment_session import ExperimentSession, SessionState
from glider.gui.runner.usb import UsbPicker, UsbWatcher
from glider.kiosk import KioskState


def _write_experiment(path: Path, name: str, recording_directory: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    session = ExperimentSession()
    session.metadata.name = name
    session.metadata.recording_directory = recording_directory
    session.save(str(path))
    return path


@pytest.fixture
def kiosk_env(tmp_path):
    usb = tmp_path / "media"
    usb.mkdir()
    return KioskState(tmp_path / "kiosk"), usb


@pytest.fixture
def pi_window(qtbot, main_window_factory):
    w = main_window_factory(desktop_mode=False)
    w.resize(800, 480)
    w.show()
    qtbot.waitUntil(w._pi_header.isVisible)
    return w


def _start(w, kiosk, usb):
    w.start_kiosk(kiosk, [usb], watch=False)


def _name(w) -> str:
    return w._core.session.metadata.name


# --- boot -------------------------------------------------------------------


def test_boot_loads_the_last_experiment_and_waits_for_start(pi_window, kiosk_env, tmp_path):
    kiosk, usb = kiosk_env
    kiosk.remember(_write_experiment(tmp_path / "src" / "proto.glider", "Proto"))
    _start(pi_window, kiosk, usb)
    assert _name(pi_window) == "Proto"
    assert kiosk.is_kiosk_copy(pi_window._core.session.file_path)
    # Loaded, never started: a power cut does not restart a run.
    assert pi_window._core.state.name not in ("RUNNING", "PAUSED", "INITIALIZING")


def test_boot_with_a_broken_last_experiment_says_so(pi_window, kiosk_env):
    kiosk, usb = kiosk_env
    kiosk.promote(kiosk.stage(b"{ not an experiment"), "broken.glider", "x")
    _start(pi_window, kiosk, usb)
    assert pi_window._notice_bar.isVisible()
    assert "broken" in pi_window._notice_bar.text()


def test_boot_with_nothing_remembered_is_quiet(pi_window, kiosk_env):
    kiosk, usb = kiosk_env
    _start(pi_window, kiosk, usb)
    assert not pi_window._cut_off_bar.isVisible()
    assert not pi_window._notice_bar.isVisible()


# --- cut-off runs -----------------------------------------------------------------


def test_a_cut_off_run_is_shown_with_its_folder(pi_window, kiosk_env, tmp_path):
    kiosk, usb = kiosk_env
    folder = tmp_path / "data" / "proto_run004"
    folder.mkdir(parents=True)
    kiosk.begin_run(folder, "proto.glider")  # ...and the power went
    _start(pi_window, kiosk, usb)
    bar = pi_window._cut_off_bar
    assert bar.isVisible()
    assert "cut off" in bar.text()
    assert "proto_run004" in bar.text()
    bar._ok.click()
    assert not bar.isVisible()
    assert kiosk.pending_interrupted() is None


def test_the_cut_off_banner_and_a_critical_notice_still_fit_480(pi_window, kiosk_env, qtbot):
    kiosk, usb = kiosk_env
    kiosk.begin_run(Path("/home/glider/data/" + "very_long_experiment_name_" * 4 + "run001"), "x")
    _start(pi_window, kiosk, usb)
    pi_window._notify_user("UNSAFE STATE", "Hardware may still be active. " * 6, level="critical")
    qtbot.wait(10)
    hint = pi_window.minimumSizeHint()
    assert hint.height() <= 480 and hint.width() <= 800
    assert pi_window.height() == 480
    # Together they would not fit, so the banner steps aside for the notice...
    bar = pi_window._cut_off_bar
    assert bar.is_pending() and not bar.isVisible()
    # ...and comes back once the notice has been read.
    pi_window._notice_bar.dismiss()
    assert bar.isVisible()
    qtbot.wait(10)
    assert pi_window.minimumSizeHint().height() <= 480


def test_portrait_cut_off_banner_does_not_widen_the_window(qtbot, main_window_factory, kiosk_env):
    kiosk, usb = kiosk_env
    w = main_window_factory(desktop_mode=False)
    w.resize(480, 800)
    w.show()
    kiosk.begin_run(Path("/home/glider/data/" + "x" * 200), "x")
    _start(w, kiosk, usb)
    assert w.minimumSizeHint().width() <= 480
    assert w.width() == 480


def test_a_clean_run_clears_the_live_run_marker(pi_window, kiosk_env):
    kiosk, usb = kiosk_env
    _start(pi_window, kiosk, usb)
    pi_window._kiosk_begin_run(Path("/tmp/run1"))
    assert (kiosk.root / "active_run.json").exists()
    pi_window._on_core_state_change(SessionState.RUNNING)
    assert (kiosk.root / "active_run.json").exists()
    pi_window._on_core_state_change(SessionState.STOPPING)
    assert (kiosk.root / "active_run.json").exists()
    pi_window._on_core_state_change(SessionState.READY)
    assert not (kiosk.root / "active_run.json").exists()


def test_start_marks_the_run_before_it_goes_live_and_a_failed_start_clears_it(
    pi_window, kiosk_env, monkeypatch, tmp_path
):
    import asyncio

    kiosk, usb = kiosk_env
    _start(pi_window, kiosk, usb)
    folder = tmp_path / "data" / "x_run001"
    marker = kiosk.root / "active_run.json"
    seen = []

    async def boom():
        seen.append(marker.exists())  # written (and fsynced) before the start
        raise RuntimeError("no board")

    monkeypatch.setattr(pi_window, "_apply_recording_directory", lambda: folder)
    monkeypatch.setattr(pi_window._core, "start_experiment", boom)
    monkeypatch.setattr(pi_window, "_notify_user", lambda *a, **k: None)
    monkeypatch.setattr(
        "glider.gui.main_window.compute_readiness",
        lambda core: type("R", (), {"missing_field": None, "identity_message": None})(),
    )
    asyncio.get_event_loop().run_until_complete(pi_window._start_async())
    assert seen == [True]
    assert not marker.exists()


# --- USB sticks -----------------------------------------------------------------------


def test_one_file_on_a_stick_loads_and_is_kept_on_the_pi(pi_window, kiosk_env):
    kiosk, usb = kiosk_env
    _start(pi_window, kiosk, usb)
    on_stick = _write_experiment(usb / "sda1" / "Chamber A.glider", "Chamber A")
    pi_window._usb_watcher.poll()
    assert _name(pi_window) == "Chamber A"
    copy = kiosk.last_experiment()
    assert copy is not None and copy.name == "Chamber A.glider"
    assert Path(pi_window._core.session.file_path) == copy
    assert copy.read_bytes() == on_stick.read_bytes()
    assert "take the stick out" in pi_window._notice_bar.text()


def test_a_stick_already_in_at_power_on_is_loaded(pi_window, kiosk_env):
    kiosk, usb = kiosk_env
    _write_experiment(usb / "sda1" / "boot.glider", "Boot")
    _start(pi_window, kiosk, usb)
    assert _name(pi_window) == "Boot"


def test_a_stick_left_in_across_reboots_does_not_reload(pi_window, kiosk_env, monkeypatch):
    kiosk, usb = kiosk_env
    on_stick = _write_experiment(usb / "sda1" / "same.glider", "Same")
    kiosk.promote(kiosk.stage(on_stick.read_bytes()), on_stick.name, on_stick)
    loads = []
    monkeypatch.setattr(pi_window, "_load_from_usb", lambda p: loads.append(p))
    _start(pi_window, kiosk, usb)
    assert loads == []
    assert _name(pi_window) == "Same"  # the boot load of the kept copy


def test_several_files_open_the_picker(pi_window, kiosk_env, qtbot):
    kiosk, usb = kiosk_env
    _start(pi_window, kiosk, usb)
    _write_experiment(usb / "sda1" / "one.glider", "One")
    _write_experiment(usb / "sda1" / "protocols" / "two.glider", "Two")
    pi_window._usb_watcher.poll()
    picker = pi_window._usb_picker
    assert isinstance(picker, UsbPicker)
    qtbot.waitUntil(picker.isVisible)
    buttons = picker.buttons()
    assert [b.text().split("\n")[0] for b in buttons] == ["one", "two"]
    assert all(b.minimumHeight() >= 56 for b in buttons)
    buttons[1].click()
    assert _name(pi_window) == "Two"
    assert kiosk.last_experiment().name == "two.glider"
    assert pi_window._usb_picker is None


def test_the_picker_fits_the_screen_with_many_files(pi_window, kiosk_env, tmp_path):
    _, usb = kiosk_env
    files = [usb / "sda1" / f"protocol_{i:02d}.glider" for i in range(20)]
    picker = UsbPicker(files, [usb], note="Unsaved changes will be lost.", parent=pi_window)
    assert picker.minimumSizeHint().height() <= 480
    assert picker.minimumSizeHint().width() <= 480
    picker.deleteLater()


def test_unsaved_changes_ask_instead_of_auto_loading(pi_window, kiosk_env):
    kiosk, usb = kiosk_env
    _start(pi_window, kiosk, usb)
    pi_window._core.session.name = "Edited here"  # marks the session dirty
    _write_experiment(usb / "sda1" / "only.glider", "Only")
    pi_window._usb_watcher.poll()
    assert _name(pi_window) == "Edited here"
    assert pi_window._usb_picker is not None
    assert pi_window._usb_picker.findChild(type(pi_window._notice_bar._label), "usbPickerNote")


def test_a_bad_file_says_so_and_keeps_the_current_experiment(pi_window, kiosk_env, tmp_path):
    kiosk, usb = kiosk_env
    kiosk.remember(_write_experiment(tmp_path / "src" / "good.glider", "Good"))
    _start(pi_window, kiosk, usb)
    bad = usb / "sda1" / "bad.glider"
    bad.parent.mkdir(parents=True)
    bad.write_text("this is not json", encoding="utf-8")
    pi_window._usb_watcher.poll()
    assert _name(pi_window) == "Good"
    assert kiosk.last_experiment().name == "good.glider"
    text = pi_window._notice_bar.text()
    assert "bad.glider" in text and "Still loaded: Good" in text
    assert not (kiosk.root / "incoming.glider").exists()


def test_a_stick_during_a_run_waits_for_the_run_to_end(pi_window, kiosk_env, monkeypatch):
    kiosk, usb = kiosk_env
    _start(pi_window, kiosk, usb)
    before = _name(pi_window)
    live = {"on": True}
    monkeypatch.setattr(pi_window, "_run_is_live", lambda: live["on"])
    _write_experiment(usb / "sda1" / "later.glider", "Later")
    pi_window._usb_watcher.poll()
    assert _name(pi_window) == before
    assert pi_window._usb_picker is None
    assert "when this run ends" in pi_window._notice_bar.text()
    # The run ends: the stick is offered (a question, not an automatic load).
    live["on"] = False
    offered = []
    monkeypatch.setattr(pi_window, "_offer_usb", lambda files, auto: offered.append((files, auto)))
    pi_window._kiosk_run_over()
    from PySide6.QtWidgets import QApplication

    QApplication.processEvents()
    assert offered and offered[0][1] is False
    assert [p.name for p in offered[0][0]] == ["later.glider"]


def test_a_desktop_recording_folder_is_replaced_on_the_pi(pi_window, kiosk_env):
    kiosk, usb = kiosk_env
    _start(pi_window, kiosk, usb)
    _write_experiment(usb / "sda1" / "pc.glider", "PC", recording_directory="Data/Runs")
    pi_window._usb_watcher.poll()
    assert _name(pi_window) == "PC"
    assert pi_window._core.session.metadata.recording_directory == ""
    assert not pi_window._core.session.is_dirty


def test_opening_a_file_on_the_pi_makes_it_the_last_experiment(pi_window, kiosk_env, tmp_path):
    kiosk, usb = kiosk_env
    _start(pi_window, kiosk, usb)
    opened = _write_experiment(tmp_path / "elsewhere" / "opened.glider", "Opened")
    assert pi_window._load_experiment_path(str(opened))
    assert kiosk.last_experiment().name == "opened.glider"


def test_no_kiosk_without_start_kiosk(qtbot, main_window_factory):
    """Tests and the desktop never touch ~/.glider/kiosk: only the runner launch starts it."""
    w = main_window_factory(desktop_mode=False)
    assert w._kiosk is None and w._usb_watcher is None
    w._kiosk_run_over()  # harmless


def test_usb_watcher_announces_only_new_sticks(qtbot, tmp_path):
    usb = tmp_path / "media"
    usb.mkdir()
    watcher = UsbWatcher([usb])
    seen = []
    watcher.files_found.connect(seen.append)
    assert watcher.poll() == []
    stick = usb / "sda1"
    _write_experiment(stick / "a.glider", "A")
    watcher.poll()
    watcher.poll()  # left in: not announced again
    assert len(seen) == 1
    (stick / "a.glider").unlink()
    watcher.poll()  # pulled out: silent
    _write_experiment(stick / "a.glider", "A")
    watcher.poll()  # back in: announced
    assert len(seen) == 2


def test_a_file_named_on_the_command_line_wins_and_is_remembered(pi_window, kiosk_env, tmp_path):
    kiosk, usb = kiosk_env
    kiosk.remember(_write_experiment(tmp_path / "old" / "old.glider", "Old"))
    named = _write_experiment(tmp_path / "cli" / "named.glider", "Named")
    assert pi_window._load_experiment_path(str(named))  # what --file does, before the kiosk
    _start(pi_window, kiosk, usb)
    assert _name(pi_window) == "Named"
    assert kiosk.last_experiment().name == "named.glider"

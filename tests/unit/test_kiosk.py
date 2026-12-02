"""The Pi kiosk's persistent state: last experiment, live-run marker, USB scan (LL-67/68)."""

from __future__ import annotations

import json
import os
from pathlib import Path

from glider import kiosk as kiosk_mod
from glider.kiosk import (
    INTERRUPTED_NOTE,
    KioskState,
    default_kiosk_dir,
    default_usb_roots,
    find_glider_files,
    recording_dir_unusable,
)


def _promote(state: KioskState, data: bytes, name: str, source: str = "/media/x") -> Path:
    return state.promote(state.stage(data), name, source)


# --- last experiment ---------------------------------------------------------


def test_no_last_experiment_on_a_fresh_pi(tmp_path):
    assert KioskState(tmp_path / "kiosk").last_experiment() is None


def test_promote_keeps_the_original_name_and_becomes_the_last(tmp_path):
    state = KioskState(tmp_path / "kiosk")
    target = _promote(state, b"one", "Fear conditioning.glider")
    assert target.name == "Fear conditioning.glider"
    assert target.read_bytes() == b"one"
    assert state.last_experiment() == target
    assert state.is_kiosk_copy(target)
    assert not (state.root / "incoming.glider").exists()


def test_a_new_experiment_replaces_the_old_copy(tmp_path):
    state = KioskState(tmp_path / "kiosk")
    old = _promote(state, b"one", "a.glider")
    new = _promote(state, b"two", "b.glider")
    assert state.last_experiment() == new
    assert not old.exists()
    assert list((state.root / "current").iterdir()) == [new]


def test_matches_last_compares_the_source_bytes(tmp_path):
    state = KioskState(tmp_path / "kiosk")
    assert not state.matches_last(b"one")
    _promote(state, b"one", "a.glider")
    assert state.matches_last(b"one")
    assert not state.matches_last(b"two")


def test_last_experiment_survives_a_lost_last_json(tmp_path):
    state = KioskState(tmp_path / "kiosk")
    target = _promote(state, b"one", "a.glider")
    (state.root / "last.json").unlink()
    assert state.last_experiment() == target


def test_remember_copies_an_opened_file(tmp_path):
    state = KioskState(tmp_path / "kiosk")
    source = tmp_path / "proto.glider"
    source.write_bytes(b"proto")
    copy = state.remember(source)
    assert copy is not None and copy != source
    assert copy.read_bytes() == b"proto"
    assert json.loads((state.root / "last.json").read_text())["source"] == str(source)


def test_remember_leaves_the_kiosk_copy_alone(tmp_path):
    state = KioskState(tmp_path / "kiosk")
    target = _promote(state, b"one", "a.glider")
    before = (state.root / "last.json").read_text()
    assert state.remember(target) == target
    assert (state.root / "last.json").read_text() == before


def test_remember_of_a_missing_file_does_not_raise(tmp_path):
    assert KioskState(tmp_path / "kiosk").remember(tmp_path / "gone.glider") is None


# --- live-run marker -----------------------------------------------------------


def test_a_clean_run_leaves_nothing_to_report(tmp_path):
    state = KioskState(tmp_path / "kiosk")
    state.begin_run(tmp_path / "run1", "exp.glider")
    state.end_run()
    assert state.recover_interrupted() is None
    assert state.pending_interrupted() is None


def test_a_run_still_marked_at_boot_was_cut_off(tmp_path):
    state = KioskState(tmp_path / "kiosk")
    folder = tmp_path / "data" / "exp_run003"
    folder.mkdir(parents=True)
    state.begin_run(folder, "exp.glider")
    # Power cut: no end_run. Next boot:
    run = KioskState(tmp_path / "kiosk").recover_interrupted()
    assert run is not None
    assert run.folder == folder
    assert run.experiment == "exp.glider"
    assert run.started
    assert "cut off" in (folder / INTERRUPTED_NOTE).read_text(encoding="utf-8")
    assert not (state.root / "active_run.json").exists()


def test_the_cut_off_record_stays_until_dismissed(tmp_path):
    state = KioskState(tmp_path / "kiosk")
    state.begin_run(None, "exp.glider")
    assert state.recover_interrupted() is not None
    # A second power cut before anyone looked: still reported.
    assert state.recover_interrupted() is not None
    state.dismiss_interrupted()
    assert state.recover_interrupted() is None


def test_a_run_with_no_folder_is_still_reported(tmp_path):
    state = KioskState(tmp_path / "kiosk")
    state.begin_run(None, None)
    run = state.recover_interrupted()
    assert run is not None and run.folder is None


def test_a_half_written_marker_is_dropped(tmp_path):
    state = KioskState(tmp_path / "kiosk")
    state.root.mkdir(parents=True)
    (state.root / "active_run.json").write_text("{not json")
    assert state.recover_interrupted() is None
    assert not (state.root / "active_run.json").exists()


# --- USB scan --------------------------------------------------------------------


def test_find_glider_files_on_mounted_sticks(tmp_path):
    root = tmp_path / "media"
    stick = root / "sda1"
    (stick / "protocols" / "old" / "deep").mkdir(parents=True)
    (stick / "b.glider").write_text("x")
    (stick / "A.GLIDER").write_text("x")
    (stick / "notes.txt").write_text("x")
    (stick / "._b.glider").write_text("x")  # macOS resource fork
    (stick / "protocols" / "c.glider").write_text("x")
    (stick / "protocols" / "old" / "deep" / "too_deep.glider").write_text("x")
    (stick / ".Trashes").mkdir()
    (stick / ".Trashes" / "d.glider").write_text("x")
    names = [p.name for p in find_glider_files([root, tmp_path / "not-mounted"])]
    assert names == ["A.GLIDER", "b.glider", "c.glider"]


def test_find_glider_files_with_nothing_mounted(tmp_path):
    assert find_glider_files([tmp_path / "missing"]) == []


def test_recording_dir_unusable(tmp_path):
    usb = tmp_path / "media"
    (usb / "sda1").mkdir(parents=True)
    assert not recording_dir_unusable("", [usb])
    assert not recording_dir_unusable(str(tmp_path / "data"), [usb])
    assert recording_dir_unusable("Data/runs", [usb])  # relative: another PC's folder
    assert recording_dir_unusable(str(usb / "sda1" / "runs"), [usb])  # the ro stick


def test_default_dirs_and_their_overrides(tmp_path, monkeypatch):
    monkeypatch.delenv(kiosk_mod.KIOSK_DIR_ENV, raising=False)
    monkeypatch.delenv(kiosk_mod.USB_ROOTS_ENV, raising=False)
    assert default_kiosk_dir() == Path.home() / ".glider" / "kiosk"
    assert Path("/media/glider-usb") in default_usb_roots()
    monkeypatch.setenv(kiosk_mod.KIOSK_DIR_ENV, str(tmp_path / "k"))
    monkeypatch.setenv(kiosk_mod.USB_ROOTS_ENV, f"{tmp_path / 'a'}{os.pathsep}{tmp_path / 'b'}")
    assert default_kiosk_dir() == tmp_path / "k"
    assert default_usb_roots() == [tmp_path / "a", tmp_path / "b"]

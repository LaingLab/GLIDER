"""One log file per launch under ~/.glider/logs, the last few kept (LL-43)."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pytest

from glider import log_files


@pytest.fixture
def session_log(tmp_path):
    """Starts a launch log in tmp_path and always detaches it again."""
    log_files.stop_session_log()
    yield tmp_path
    log_files.stop_session_log()


def test_the_suite_never_logs_into_the_real_home_folder():
    """conftest points GLIDER_LOG_DIR at a temporary folder."""
    folder = log_files.log_dir()
    assert os.environ.get(log_files.ENV_VAR)
    assert not folder.resolve().is_relative_to((Path.home() / ".glider").resolve())


def test_log_dir_defaults_to_the_config_dir(monkeypatch, tmp_path):
    from glider.core import config as config_module

    monkeypatch.delenv(log_files.ENV_VAR, raising=False)
    cfg = config_module.GliderConfig()
    cfg.paths.user_config_dir = tmp_path / "cfg"
    monkeypatch.setattr(config_module, "_config", cfg)
    assert log_files.log_dir() == tmp_path / "cfg" / "logs"


def test_a_launch_writes_its_own_file(session_log):
    path = log_files.start_session_log(session_log)
    assert path is not None and path.parent == session_log
    assert path.name.startswith("glider-") and path.suffix == ".log"
    assert log_files.current_log_file() == path

    logging.getLogger("glider.test").error("something broke")
    assert "something broke" in log_files.tail()
    # A second call is the same launch, not a second file.
    assert log_files.start_session_log(session_log) == path


def test_only_the_newest_launches_are_kept(session_log):
    for i in range(25):
        (session_log / f"glider-20260101-0000{i:02d}-1.log").write_text("old")
    rollover = session_log / "glider-20260101-000000-1.log.1"
    rollover.write_text("old rollover")
    unrelated = session_log / "notes.txt"
    unrelated.write_text("keep me")

    path = log_files.start_session_log(session_log, keep=5)

    remaining = sorted(p.name for p in session_log.glob("glider-*.log"))
    assert len(remaining) == 5
    assert path.name in remaining  # this launch always survives
    assert "glider-20260101-000024-1.log" in remaining  # the newest old ones stay
    assert not rollover.exists()  # went with its launch
    assert unrelated.exists()


def test_tail_spans_a_rollover(tmp_path):
    main = tmp_path / "glider-x.log"
    (tmp_path / "glider-x.log.1").write_text("".join(f"old {i}\n" for i in range(10)))
    main.write_text("new 0\nnew 1\n")
    assert log_files.tail(main, lines=4).splitlines() == ["old 8", "old 9", "new 0", "new 1"]


def test_tail_without_a_log_is_empty(session_log):
    assert log_files.tail() == ""


def test_an_unwritable_folder_does_not_stop_glider(session_log, caplog):
    blocker = session_log / "not-a-folder"
    blocker.write_text("")
    with caplog.at_level(logging.WARNING):
        assert log_files.start_session_log(blocker / "logs") is None
    assert log_files.current_log_file() is None
    assert any("Could not open a log file" in r.getMessage() for r in caplog.records)

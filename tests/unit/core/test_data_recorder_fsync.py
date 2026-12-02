"""The device-state CSV reaches the disk, not just the OS cache (LL-67).

On the Pi kiosk a power cut is an ordinary way for a run to end, so the header,
a bounded window of rows, and the footer are fsynced, the periodic one off the
write path.
"""

from __future__ import annotations

import threading
import time

import pytest

from glider.core import data_recorder as dr
from glider.core.data_recorder import DataRecorder
from glider.core.hardware_manager import HardwareManager


@pytest.fixture
def fsyncs(monkeypatch):
    calls: list[str] = []
    real = dr.os.fsync

    def _fsync(fd):
        calls.append(threading.current_thread().name)
        real(fd)

    monkeypatch.setattr(dr.os, "fsync", _fsync)
    return calls


@pytest.mark.asyncio
async def test_header_rows_and_footer_are_fsynced(tmp_path, fsyncs):
    recorder = DataRecorder(HardwareManager(), output_dir=tmp_path, sample_interval=10.0)
    recorder.set_camera_driven(True)

    await recorder.start("fsync_test")
    assert len(fsyncs) == 1  # the header, straight away

    t0 = time.time()
    for i in range(dr._FSYNC_INTERVAL_ROWS - 1):
        await recorder.record_at_frame(i, t0 + i / 30)
    assert len(fsyncs) == 1  # rows are flushed, not fsynced one by one

    await recorder.record_at_frame(dr._FSYNC_INTERVAL_ROWS, t0 + 10)
    deadline = time.monotonic() + 2
    while len(fsyncs) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert fsyncs[1] == "data-recorder-fsync"  # off the write path

    path = await recorder.stop()
    assert fsyncs[-1] == threading.current_thread().name  # the footer, before close
    assert "# End Time" in path.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_a_failing_fsync_does_not_break_the_recording(tmp_path, monkeypatch):
    def _broken(fd):
        raise OSError("not supported here")

    monkeypatch.setattr(dr.os, "fsync", _broken)
    recorder = DataRecorder(HardwareManager(), output_dir=tmp_path, sample_interval=10.0)
    recorder.set_camera_driven(True)
    await recorder.start("broken_fsync")
    await recorder.record_at_frame(1, time.time())
    path = await recorder.stop()
    assert "# End Time" in path.read_text(encoding="utf-8")

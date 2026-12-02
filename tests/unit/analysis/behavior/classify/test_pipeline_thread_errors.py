"""A pipeline thread's error goes to the log, not stdout (LL-42/43)."""

from __future__ import annotations

import logging
import threading
import types

from glider.analysis.behavior.classify.pipeline import LiveInferencePipeline


class _Worker(threading.Thread):
    def __init__(self, name: str, error: str | None = None) -> None:
        super().__init__(name=name, daemon=True)
        self.error = error

    def run(self) -> None:
        pass


def test_a_thread_error_is_logged_not_printed(capsys, caplog):
    pipeline = LiveInferencePipeline.__new__(LiveInferencePipeline)  # skip model loading
    pipeline.config = types.SimpleNamespace(display=False)
    pipeline.is_sequence = True
    pipeline.stop_event = threading.Event()
    pipeline.producer = _Worker("producer", "failed to open video source 'x.mp4'")
    pipeline.tracker = _Worker("tracker")
    pipeline.seq_classifier = _Worker("classifier")
    pipeline.display = _Worker("display")
    pipeline.frame_consumers = []

    with caplog.at_level(logging.ERROR, logger="glider.analysis.behavior.classify.pipeline"):
        pipeline.run()

    assert capsys.readouterr().out == ""
    [record] = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert "producer" in record.getMessage()
    assert "failed to open video source" in record.getMessage()

import csv
from pathlib import Path

import pandas as pd
import pytest

from glider.analysis.behavior.classify import ethogram_from_labels


def test_ethogram_from_labels_uses_glider_primitives():
    labels = ["rear", "rear", "groom", "groom", "groom", "rear"]
    result = ethogram_from_labels(labels, fps=30.0)

    # per-frame ethogram
    assert list(result.ethogram["name"]) == labels
    # intervals: 3 contiguous runs (rear x2-frames, groom x3, rear x1)
    assert len(result.intervals) == 3
    assert list(result.intervals["state"]) == ["rear", "groom", "rear"]
    # bouts: glider.analysis.ethogram.compute_bouts returns a dict[state -> Series
    # of bout durations] (NOT a DataFrame). Two rear runs, one groom run.
    assert set(result.bouts) == {"rear", "groom"}
    assert len(result.bouts["rear"]) == 2
    assert len(result.bouts["groom"]) == 1
    # transitions: count DataFrame (from_state, to_state, count)
    assert isinstance(result.transitions, pd.DataFrame)


class _FakePipeline:
    """Stand-in for LiveInferencePipeline: writes a canned ethogram CSV on
    run() so we can exercise classify()'s config mapping, CSV read-back,
    effective-fps math and output-file writing without cv2/yolo/torch."""

    _rows = [("rear", 0), ("rear", 1), ("groom", 2), ("groom", 3), ("groom", 4), ("rear", 5)]

    def __init__(self, config):
        self.config = config

        class _Producer:
            fps = 30.0

        self.producer = _Producer()

    def run(self):
        with self.config.ethogram_csv.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame", "behavior"])
            for lab, fidx in self._rows:
                w.writerow([fidx, lab])


def _patch_pipeline(monkeypatch):
    import glider.analysis.behavior.classify as mod

    monkeypatch.setattr(mod, "LiveInferencePipeline", _FakePipeline)


def test_classify_maps_config_reads_csv_and_writes_outputs(tmp_path, monkeypatch):
    _patch_pipeline(monkeypatch)

    from glider.analysis.behavior.classify import classify

    out = tmp_path / "out"
    result = classify(
        video="clip.mp4",
        model_path="model.pkl",
        yolo_path="yolo.pt",
        keypoint_names=["nose", "tail"],
        output_dir=out,
        predict_every=1,  # effective_fps == producer.fps
    )

    # Labels recovered from the canned CSV feed the ethogram glue.
    assert list(result.ethogram["name"]) == ["rear", "rear", "groom", "groom", "groom", "rear"]
    assert list(result.intervals["state"]) == ["rear", "groom", "rear"]

    # Output CSVs land in output_dir.
    bouts = pd.read_csv(out / "bouts.csv")
    stats = pd.read_csv(out / "stats.csv")
    transitions = pd.read_csv(out / "transitions.csv")

    # bouts.csv: one row per bout (2 rear runs + 1 groom run).
    assert len(bouts) == 3
    assert set(bouts["state"]) == {"rear", "groom"}

    # stats.csv: durations in seconds. The groom run covers frames 2, 3 and 4
    # at 30 fps, so it occupies 3/30 s — a run of n frames is charged n frame
    # periods, not n-1. n_bouts counts runs, not frames.
    groom = stats.set_index("state").loc["groom"]
    assert groom["n_bouts"] == 1
    assert groom["total_s"] == pytest.approx(3 / 30.0)
    assert groom["mean_s"] == pytest.approx(3 / 30.0)

    # Every frame is accounted for: nothing falls between the bouts.
    assert stats["total_s"].sum() == pytest.approx(6 / 30.0)
    assert stats["fraction"].sum() == pytest.approx(1.0)

    assert set(transitions.columns) >= {"from_state", "to_state", "count"}


def test_classify_missing_ethogram_without_error_yields_empty_result(tmp_path, monkeypatch):
    import glider.analysis.behavior.classify as mod

    class _SilentPipeline(_FakePipeline):
        def run(self):  # never writes the ethogram CSV, records no error
            pass

    monkeypatch.setattr(mod, "LiveInferencePipeline", _SilentPipeline)

    out = tmp_path / "out"
    result = mod.classify(
        video="clip.mp4",
        model_path="model.pkl",
        yolo_path="yolo.pt",
        keypoint_names=["nose", "tail"],
        output_dir=out,
    )

    assert result.intervals.empty
    assert result.bouts == {}
    assert (out / "bouts.csv").exists()


def test_classify_missing_ethogram_with_producer_error_raises(tmp_path, monkeypatch):
    import glider.analysis.behavior.classify as mod

    class _FailingPipeline(_FakePipeline):
        def __init__(self, config):
            super().__init__(config)
            self.producer.error = "could not open video source"

        def run(self):  # fails to produce output and flags the error
            pass

    monkeypatch.setattr(mod, "LiveInferencePipeline", _FailingPipeline)

    with pytest.raises(RuntimeError, match="could not open video source"):
        mod.classify(
            video="bad.mp4",
            model_path="model.pkl",
            yolo_path="yolo.pt",
            keypoint_names=["nose", "tail"],
            output_dir=tmp_path / "out",
        )


def test_a_failed_rerun_does_not_report_the_previous_runs_ethogram(tmp_path, monkeypatch):
    import glider.analysis.behavior.classify as mod

    out = tmp_path / "out"
    out.mkdir()
    (out / "ethogram_raw.csv").write_text("frame,behavior\n0,rear\n1,rear\n")

    class _SilentPipeline(_FakePipeline):
        def run(self):  # writes nothing this time
            pass

    monkeypatch.setattr(mod, "LiveInferencePipeline", _SilentPipeline)
    result = mod.classify(
        video="clip.mp4",
        model_path="model.pkl",
        yolo_path="yolo.pt",
        keypoint_names=["nose", "tail"],
        output_dir=out,
    )

    assert result.intervals.empty
    assert not (out / "ethogram_raw.csv").exists()


def test_a_stage_failure_mid_run_raises_even_though_an_ethogram_was_written(
    tmp_path, monkeypatch
):
    import glider.analysis.behavior.classify as mod

    class _TruncatedPipeline(_FakePipeline):
        def __init__(self, config):
            super().__init__(config)

            class _Tracker:
                error = "pose inference failed on frame 3: boom"

            self.tracker = _Tracker()

        def run(self):  # the classifier flushes the frames it had
            super().run()

    monkeypatch.setattr(mod, "LiveInferencePipeline", _TruncatedPipeline)
    with pytest.raises(RuntimeError, match="pose inference failed on frame 3"):
        mod.classify(
            video="clip.mp4",
            model_path="model.pkl",
            yolo_path="yolo.pt",
            keypoint_names=["nose", "tail"],
            output_dir=tmp_path / "out",
        )


class TestFreezingIsAnOrdinaryState:
    """Freezing and darting override the postural label, so they are values of
    `behavior` — and every table that counts behaviours counts them too. No
    separate speed files: a second pair saying the same thing is a second
    answer to a question that has one."""

    def _run(self, tmp_path, monkeypatch, behaviors):
        import glider.analysis.behavior.classify as mod

        class _Pipeline(_FakePipeline):
            def run(self):
                path = Path(self.config.ethogram_csv)
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["frame", "behavior", "speed_px_frame", "speed_cm_s"])
                    for i, behavior in enumerate(behaviors):
                        w.writerow([i, behavior, "1.0", ""])

        monkeypatch.setattr(mod, "LiveInferencePipeline", _Pipeline)
        monkeypatch.setattr(mod, "_video_fps", lambda _v: 30.0)
        out = tmp_path / "out"
        mod.classify(
            video="clip.mp4",
            model_path="m.pkl",
            yolo_path="y.pt",
            keypoint_names=["nose", "tail"],
            output_dir=out,
            predict_every=1,
        )
        return out

    def test_freezing_is_counted_in_the_one_stats_table(self, tmp_path, monkeypatch):
        out = self._run(tmp_path, monkeypatch, ["groom"] * 10 + ["freezing"] * 30 + ["groom"] * 10)
        stats = pd.read_csv(out / "stats.csv", keep_default_na=False).set_index("state")
        assert stats.loc["freezing", "n_bouts"] == 1
        assert stats.loc["freezing", "total_s"] == pytest.approx(1.0)  # 30 frames @ 30 fps

    def test_the_overridden_frames_are_not_also_counted_as_posture(self, tmp_path, monkeypatch):
        out = self._run(tmp_path, monkeypatch, ["groom"] * 10 + ["freezing"] * 30 + ["groom"] * 10)
        stats = pd.read_csv(out / "stats.csv", keep_default_na=False).set_index("state")
        assert stats.loc["groom", "total_s"] == pytest.approx(20 / 30.0)
        assert stats["fraction"].sum() == pytest.approx(1.0)

    def test_no_separate_speed_files_are_written(self, tmp_path, monkeypatch):
        out = self._run(tmp_path, monkeypatch, ["groom"] * 10 + ["darting"] * 5 + ["groom"] * 10)
        assert not (out / "speed_stats.csv").exists()
        assert not (out / "speed_bouts.csv").exists()

    def test_darting_bouts_reach_bouts_csv(self, tmp_path, monkeypatch):
        out = self._run(tmp_path, monkeypatch, ["groom"] * 10 + ["darting"] * 5 + ["groom"] * 10)
        bouts = pd.read_csv(out / "bouts.csv", keep_default_na=False)
        assert "darting" in set(bouts["state"])

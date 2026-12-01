"""Which run, which snapshot, and which defaults a conversion picks (LL-97)."""

from __future__ import annotations

import os
from pathlib import Path

import yaml

from glider_dlc.convert import build_sidecar, find_dlc_config, find_dlc_snapshot
from glider_dlc.env import child_env


def test_two_best_snapshots_take_the_later_epoch(dlc_dir):
    """DLC writes a new `best` when it improves; the later one is current."""
    folder = dlc_dir(snapshots=("snapshot-best-050.pt", "snapshot-best-120.pt"))

    assert find_dlc_snapshot(folder).name == "snapshot-best-120.pt"


def test_a_detector_snapshot_is_never_the_pose_model(dlc_dir):
    """A top-down run keeps its detector's weights beside the pose model's."""
    folder = dlc_dir(snapshots=("snapshot-100.pt", "snapshot-detector-250.pt"))

    assert find_dlc_snapshot(folder).name == "snapshot-100.pt"


def test_a_project_converts_its_newest_training_run(tmp_path):
    """Pointing at a project with shuffle1 and a newer shuffle2 must not
    silently convert shuffle1 because its path sorts first."""
    runs = {}
    for i, run in enumerate(("shuffle1", "shuffle2")):
        d = tmp_path / "project" / "dlc-models-pytorch" / run / "train"
        d.mkdir(parents=True)
        (d / "pytorch_config.yaml").write_text(yaml.safe_dump({"run": run}))
        snap = d / "snapshot-100.pt"
        snap.write_bytes(b"weights")
        stamp = 1_000_000 + i * 1000
        os.utime(snap, (stamp, stamp))
        runs[run] = d

    assert find_dlc_config(tmp_path / "project").parent == runs["shuffle2"]
    assert find_dlc_snapshot(tmp_path / "project").parent == runs["shuffle2"]
    # Pointing at a train folder is choosing that run.
    assert find_dlc_config(runs["shuffle1"]).parent == runs["shuffle1"]


def test_apply_sigmoid_defaults_to_deeplabcuts_own_default(dlc_config):
    """DLC's HeatmapPredictor applies the sigmoid unless told not to; without it
    confidences are logits and every likelihood threshold is on the wrong scale."""
    cfg = dlc_config()
    del cfg["model"]["heads"]["bodypart"]["predictor"]["apply_sigmoid"]

    sidecar = build_sidecar(
        cfg, Path("pytorch_config.yaml"), onnx_name="model.onnx", label="t", stride=8.0
    )

    assert sidecar["apply_sigmoid"] is True


def test_the_converter_child_does_not_inherit_glider_python_variables(monkeypatch):
    """GLIDER's PYTHONPATH would put its own packages ahead of the converter
    environment's in the child."""
    monkeypatch.setenv("PYTHONPATH", "/glider/src")
    monkeypatch.setenv("PYTHONHOME", "/glider/python")
    monkeypatch.setenv("SOME_OTHER", "kept")

    env = child_env()

    assert "PYTHONPATH" not in env and "PYTHONHOME" not in env
    assert env["SOME_OTHER"] == "kept"
    assert env["PYTHONIOENCODING"] == "utf-8"

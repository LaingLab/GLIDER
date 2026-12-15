"""tools/check_data_files.py: lab data never tracked in this public repository."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_TOOL = Path(__file__).resolve().parents[2] / "tools" / "check_data_files.py"


@pytest.fixture(scope="module")
def check():
    spec = importlib.util.spec_from_file_location("check_data_files", _TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "name",
    [
        "FUGA_M1_20261207_151727.mp4",
        "clip.AVI",
        "FUGA_M1_20261207_151727DLC_train-2-7.csv",
        "FUGA_M1_20261207_151727DLC_train-2-7.meta.json",
        "vDLC_grid_boxes.npz",
        "grid_bbox_train19.pt",
        "model.onnx",
        "FUGA_M2_20261207_153924_tracking.csv",
        "rec_keypoints.csv",
    ],
)
def test_data_files_are_refused(check, tmp_path, name):
    (tmp_path / name).write_bytes(b"x")
    assert check.problems([name], tmp_path)


def test_an_oversized_file_is_refused_whatever_its_name(check, tmp_path):
    (tmp_path / "notes.txt").write_bytes(b"x" * (check.MAX_BYTES + 1))
    (found,) = check.problems(["notes.txt"], tmp_path)
    assert "MB" in found


def test_code_and_the_deliberate_assets_pass(check, tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    (tmp_path / "latency_results.csv").write_text("a,b\n")
    assert check.problems(["a.py", "latency_results.csv", *check.ALLOWED], tmp_path) == []


def test_this_repository_passes(check):
    assert check.main() == 0

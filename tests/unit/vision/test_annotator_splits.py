"""Stored train/val/test splits on every frame."""

from __future__ import annotations

import json

import pytest

from glider.vision.training.dataset import split_frames
from glider.vision.training.frames import extract_frames
from glider.vision.training.project import FrameRecord, StudioProject
from glider.vision.training.splits import (
    assign_splits,
    ensure_splits,
    leak_notice,
    leaky_videos,
    split_counts,
    video_split,
)
from tests.unit.vision.test_annotator_core import MOUSE, _clip, _label_all


@pytest.fixture
def project(tmp_path) -> StudioProject:
    return StudioProject.create(tmp_path / "proj", "Mice", MOUSE)


def _frames(video: str, n: int, start: int = 0) -> list[FrameRecord]:
    return [FrameRecord(f"{video}_{i}", video, i) for i in range(start, start + n)]


def _add(project, video: str, n: int, start: int = 0) -> list[FrameRecord]:
    project.videos[video] = f"/v/{video}.avi"
    new = _frames(video, n, start)
    project.frames.extend(new)
    assign_splits(project, new)
    return new


def test_split_round_trips(project):
    project.frames = [FrameRecord("a_0", "a", 0, split="val"), FrameRecord("a_1", "a", 1)]
    project.save()
    back = StudioProject.load(project.folder)
    assert [f.split for f in back.frames] == ["val", ""]
    assert "split" not in project.frames[1].to_dict()
    assert (
        FrameRecord.from_dict({"name": "x", "video": "a", "frame": 0, "split": "bogus"}).split == ""
    )


def test_one_video_splits_per_frame(project):
    a = _add(project, "a", 200)
    counts = split_counts(project)
    assert all(counts[s] for s in counts)
    assert 0.6 < counts["train"] / 200 < 0.8
    other = StudioProject.create(project.folder.parent / "p2", "Mice", MOUSE)
    b = _add(other, "a", 200)
    assert [f.split for f in a] == [f.split for f in b]


def test_second_video_goes_to_val_whole(project):
    a = _add(project, "a", 100)
    before = [f.split for f in a]
    b = _add(project, "b", 10)
    assert {f.split for f in b} == {"val"}
    assert [f.split for f in a] == before


def test_third_video_goes_to_train(project):
    _add(project, "a", 100)
    _add(project, "b", 10)
    assert {f.split for f in _add(project, "c", 10)} == {"train"}


def test_top_up_joins_its_video(project):
    _add(project, "a", 100)
    _add(project, "b", 10)
    assert {f.split for f in _add(project, "b", 5, start=10)} == {"val"}


def test_extract_frames_assigns_splits(project, tmp_path):
    extract_frames(project, _clip(tmp_path / "a.avi"), 6, "uniform")
    b = extract_frames(project, _clip(tmp_path / "b.avi"), 4, "uniform")
    assert all(f.split for f in project.frames)
    assert {f.split for f in b} == {"val"}
    saved = json.loads((project.folder / "studio.json").read_text())
    assert all(f["split"] for f in saved["frames"])


def _migrate_project(project):
    frames = []
    for v in "abcde":
        project.videos[v] = f"/v/{v}.avi"
        frames += _frames(v, 10)
    project.frames = list(frames)
    _label_all(project, frames)
    return frames


def test_migration_keeps_todays_export_split(project):
    frames = _migrate_project(project)
    expected = split_frames(frames, project.val_fraction, project.seed)
    assert ensure_splits(project) is True
    val = {f.name for f in expected[1]}
    assert all(f.split == ("val" if f.name in val else "train") for f in frames)
    assert ensure_splits(project) is False


def test_migration_unlabelled_frames_follow_their_video(project):
    frames = _migrate_project(project)
    extra = _frames("a", 3, start=10) + _frames("b", 3, start=10)
    project.frames += extra
    expected = split_frames(frames, project.val_fraction, project.seed)
    held = {f.video for f in expected[1]}
    ensure_splits(project)
    for f in extra:
        assert f.split == ("val" if f.video in held else "train")


def test_leaky_videos(project):
    _add(project, "a", 200)
    assert leaky_videos(project) == ["a"]
    for f in project.frames:
        f.split = "train"
    assert leaky_videos(project) == []


def test_ensure_splits_never_overwrites(project):
    frames = _migrate_project(project)
    hand = {
        f.name: s
        for f, s in zip(frames[:25], ["test", "val", "train", "val", "train"] * 5, strict=True)
    }
    for f in frames[:25]:
        f.split = hand[f.name]
    assert ensure_splits(project) is True
    assert all(f.split == hand[f.name] for f in frames[:25])
    assert all(f.split in ("train", "val", "test") for f in frames[25:])


def test_extract_migrates_a_legacy_project_first(project, tmp_path):
    frames = []
    for v in "ab":
        project.videos[v] = f"/v/{v}.avi"
        frames += _frames(v, 6)
    project.frames = list(frames)
    _label_all(project, frames)
    expected = split_frames(frames, project.val_fraction, project.seed)
    val = {f.name for f in expected[1]}
    extract_frames(project, _clip(tmp_path / "c.avi"), 4, "uniform")
    assert all(f.split == ("val" if f.name in val else "train") for f in frames)
    # migrated first, so a video is already wholly val and the new one trains
    assert {f.split for f in project.frames if f.video == "c"} == {"train"}


def test_deficit_rule_can_pick_test(project):
    project.videos.update(a="/v/a.avi", b="/v/b.avi")
    a, b = _frames("a", 70), _frames("b", 20)
    for f in a:
        f.split = "train"
    for f in b:
        f.split = "val"
    project.frames = a + b
    assert {f.split for f in _add(project, "c", 10)} == {"test"}


def test_leak_notice(project):
    assert leak_notice(project) == ""
    _add(project, "a", 200)
    assert leak_notice(project) == ""  # one video always splits per frame: nothing to act on
    project.videos["b"] = "/v/b.avi"
    assert leak_notice(project).startswith("a.avi has frames in train and in val/test \u2014 ")
    for f in project.frames:
        f.split = "train"
    assert leak_notice(project) == ""


def test_one_video_empty_val_message_does_not_mention_a_val_video(project, tmp_path):
    from glider.vision.training.dataset import DatasetError, export_dataset

    project.videos["a"] = "/x/a.mp4"
    project.frames.extend(_frames("a", 4))
    for f in project.frames:
        f.split = "train"
    _label_all(project, project.frames)
    with pytest.raises(DatasetError) as e:
        export_dataset(project)
    assert "a val video" not in str(e.value)
    assert "label more frames" in str(e.value)


# ----------------------------------------------------------------------
# a small project with every labelled frame in one split (LL-63)
# ----------------------------------------------------------------------


def _two_videos(project):
    """arena (added alone: per-frame splits) then arena2 (held out whole: val)."""
    project.videos["arena"] = "/v/arena.avi"
    a = _frames("arena", 20)
    project.frames.extend(a)
    assign_splits(project, a)
    b = _add(project, "arena2", 10)
    return a, b


def test_video_split_reports_a_whole_video(project):
    a, b = _two_videos(project)
    assert video_split(project, "arena2") == "val"
    assert video_split(project, "arena") == ""  # split per frame
    assert video_split(project, "nothing") == ""


def test_labelling_only_the_held_out_video_names_the_videos(project):
    from glider.vision.training.dataset import DatasetError, export_dataset

    _, b = _two_videos(project)
    _label_all(project, b)
    with pytest.raises(DatasetError) as e:
        export_dataset(project)
    message = str(e.value)
    assert message.startswith(
        "All 10 labelled frames are in validation (from arena2.avi, a validation video)."
    )
    assert "Label some frames from arena.avi, which is in training" in message
    assert "Move to \u2192 Train" in message


def test_empty_split_message_with_no_video_to_label(project):
    from glider.vision.training.dataset import empty_split_message

    for v in ("a", "b"):
        _add(project, v, 3)
    for f in project.frames:
        f.split = "val"
    labelled = project.frames[:4]
    message = empty_split_message(project, labelled, "train")
    assert "(from a.avi, a validation video; b.avi, a validation video)" in message
    assert "No other video has frames in training" in message
    assert message.endswith("use Move to \u2192 Train.")


def test_empty_split_message_singular_and_mixed(project):
    from glider.vision.training.dataset import empty_split_message

    _add(project, "a", 4)
    _add(project, "b", 4)
    for f in project.frames:
        f.split = "train"
    project.frames[0].split = "test"
    message = empty_split_message(project, [project.frames[0]], "val")
    assert message.startswith("The one labelled frame is in test (from a.avi, with frames in")
    assert "No other video has frames in validation" in message

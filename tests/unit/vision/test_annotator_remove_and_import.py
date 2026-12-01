"""LL-88: removing frames saves before deleting files; image import splits."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from glider.vision.training.frames import import_images
from glider.vision.training.project import FrameRecord, StudioProject
from glider.vision.training.splits import assign_splits, leaky_videos, split_counts
from tests.unit.vision.test_annotator_core import MOUSE


@pytest.fixture
def project(tmp_path) -> StudioProject:
    return StudioProject.create(tmp_path / "proj", "Mice", MOUSE)


def _images(folder: Path, n: int) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(n):
        p = folder / f"img{i:03d}.png"
        cv2.imwrite(str(p), np.full((16, 16, 3), i % 255, np.uint8))
        paths.append(p)
    return paths


def _with_frames(project: StudioProject, n: int = 3) -> list[FrameRecord]:
    project.videos["a"] = str(Path("/v/a.avi"))
    frames = [FrameRecord(f"a_f{i:06d}", "a", i, split="train") for i in range(n)]
    project.frames.extend(frames)
    project.images_dir.mkdir(parents=True, exist_ok=True)
    for f in frames:
        project.image_path(f).write_bytes(b"jpg")
    project.save()
    return frames


def test_a_failed_save_deletes_nothing(project, monkeypatch):
    frames = _with_frames(project)

    def fail():
        raise OSError("disk full")

    monkeypatch.setattr(project, "save", fail)
    with pytest.raises(OSError):
        project.remove_frames({frames[0].name})

    assert project.image_path(frames[0]).exists()
    assert [f.name for f in project.frames] == [f.name for f in frames]


def test_the_listing_is_saved_before_files_go(project, monkeypatch):
    frames = _with_frames(project)
    order = []
    real_save = project.save
    real_unlink = Path.unlink

    def save():
        order.append("save")
        real_save()

    def unlink(self, missing_ok=False):
        order.append("unlink")
        return real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(project, "save", save)
    monkeypatch.setattr(Path, "unlink", unlink)
    result = project.remove_frames({frames[0].name})

    assert order[0] == "save" and "unlink" in order
    assert result.removed == 1 and result.undeleted == []
    assert frames[0].name not in {f.name for f in StudioProject.load(project.folder).frames}


def test_an_undeletable_file_is_reported_not_raised(project, monkeypatch):
    frames = _with_frames(project)
    real_unlink = Path.unlink
    locked = project.image_path(frames[1])

    def unlink(self, missing_ok=False):
        if self == locked:
            raise PermissionError("in use")
        return real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink)
    result = project.remove_frames({frames[0].name, frames[1].name, frames[2].name})

    assert result.removed == 3
    assert result.undeleted == [locked]
    assert StudioProject.load(project.folder).frames == []


def test_remove_video_also_saves_first(project, monkeypatch):
    frames = _with_frames(project)
    monkeypatch.setattr(project, "save", lambda: (_ for _ in ()).throw(OSError("nope")))
    with pytest.raises(OSError):
        project.remove_video("a")
    assert "a" in project.videos and project.image_path(frames[0]).exists()


def test_an_image_folder_beside_a_video_is_split_per_image(project, tmp_path):
    """50 of 50 images went to val because the folder counted as a second video."""
    _with_frames(project)
    import_images(project, _images(tmp_path / "pics", 50))

    imported = [f for f in project.frames if f.video != "a"]
    splits = {f.split for f in imported}
    assert "train" in splits and "val" in splits
    assert leaky_videos(project) == []


def test_an_import_that_adds_nothing_leaves_no_folder_key(project, tmp_path):
    bad = tmp_path / "broken"
    bad.mkdir()
    (bad / "x.png").write_bytes(b"not an image")

    import_images(project, [bad / "x.png"])

    assert project.videos == {}


def test_a_video_with_an_unlisted_suffix_is_not_an_image_folder(project, tmp_path):
    video = tmp_path / "rec.ts"
    video.write_bytes(b"video")
    project.videos["rec"] = str(video)
    project.frames.append(FrameRecord("rec_f000001", "rec", 1))

    assert not project.is_image_folder("rec")
    project.frames.clear()
    assert not project.is_image_folder("rec")  # an existing file is not a folder


def test_an_image_folder_is_still_recognised(project, tmp_path):
    import_images(project, _images(tmp_path / "pics", 3))
    key = next(iter(project.videos))

    assert project.is_image_folder(key)
    assert sum(split_counts(project).values()) == 3


def test_assign_splits_still_keeps_a_new_video_whole(project):
    _with_frames(project)
    project.videos["b"] = "/v/b.avi"
    new = [FrameRecord(f"b_{i}", "b", i) for i in range(20)]
    project.frames.extend(new)
    assign_splits(project, new)
    assert len({f.split for f in new}) == 1

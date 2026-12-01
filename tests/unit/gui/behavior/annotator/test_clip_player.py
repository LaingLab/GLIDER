"""The clip player must only ever show frames of the clip being labelled (LL-99)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PySide6")
cv2 = pytest.importorskip("cv2")

from glider.analysis.behavior.annotations import AnnotationStore  # noqa: E402
from glider.gui.behavior.annotator.capture_cache import VideoCaptureCache  # noqa: E402
from glider.gui.behavior.annotator.clip_player import ClipPlayer  # noqa: E402
from glider.gui.behavior.annotator.main_window import AnnotatorWindow  # noqa: E402
from glider.gui.behavior.annotator.sampler import ProposedClip  # noqa: E402


def _video(path, value, n_frames=80):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 15.0, (32, 24))
    for _ in range(n_frames):
        writer.write(np.full((24, 32, 3), value, dtype=np.uint8))
    writer.release()
    return path


@pytest.mark.parametrize("cached", [False, True])
def test_a_failed_clip_does_not_keep_playing_the_previous_video(qtbot, tmp_path, cached):
    """set_clip on a missing file stopped the timer but kept the old capture,
    so the next trim drag (set_loop_bounds) seeked the *previous* video and
    showed its frames -- and reported their indices -- as this clip's."""
    player = ClipPlayer(capture_cache=VideoCaptureCache(max_open=2) if cached else None)
    qtbot.addWidget(player)
    assert player.set_clip(_video(tmp_path / "a.avi", 200), 10, 20, fps=15.0)
    assert player.set_clip(tmp_path / "missing.avi", 30, 40, fps=15.0) is False

    shown: list[int] = []
    player.frame_changed.connect(shown.append)
    player.set_loop_bounds(31, 40)

    assert shown == []
    assert player.loop_bounds() == (31, 40)
    player.release()


def test_loading_a_clip_does_not_loop_the_previous_video_first(qtbot, tmp_path):
    """_refresh_clip set the trim bounds before set_clip, and the bounds signal
    looped the player over the new clip's frames in the old video."""
    a = _video(tmp_path / "a.avi", 50)
    b = _video(tmp_path / "b.avi", 200)
    meta = {}
    for v in (a, b):
        ann = tmp_path / f"{v.stem}_annotations.csv"
        AnnotationStore().save_csv(ann)
        meta[v] = ann
    w = AnnotatorWindow(
        clips=[ProposedClip(0, 20, 10, 20, 0.7, str(a)), ProposedClip(0, 60, 50, 60, 0.7, str(b))],
        videos_meta=meta,
        capture_cache=VideoCaptureCache(max_open=2),
    )
    qtbot.addWidget(w)

    drawn: list[tuple[int, int]] = []  # (frame brightness, index)
    w.clip.frame_overlay = lambda f, i: (drawn.append((int(f.mean()), i)), f)[1]
    w.current = 1
    w._refresh_clip()

    assert drawn, "the new clip was shown"
    assert all(abs(mean - 200) < 10 for mean, _ in drawn), drawn
    assert w.clip.loop_bounds() == w.trim_bar.bounds()
    w.clip.release()

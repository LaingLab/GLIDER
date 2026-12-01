"""LL-110: behaviour removal unbinds clips; resume keeps other animals; render more."""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox

from glider.analysis.behavior.annotations import AnnotationStore, BehaviorZone
from glider.analysis.behavior.vocabulary import Behavior, Vocabulary
from glider.gui.behavior.annotator.sampler import ProposedClip


def _window(qtbot, tmp_path, monkeypatch):
    from glider.gui.behavior.annotator.main_window import AnnotatorWindow

    video = tmp_path / "a.mp4"
    ann = tmp_path / "a_annotations.csv"
    store = AnnotationStore()
    store.add(BehaviorZone("groom", 0, 10))
    store.save_csv(ann)
    vocab = Vocabulary([Behavior("groom", "g"), Behavior("rear", "r")])
    clips = [ProposedClip(0, 5, 0, 10, 0.5, str(video))]
    window = AnnotatorWindow(
        clips=clips, videos_meta={video: ann}, vocab=vocab, vocab_path=tmp_path / "vocab.json"
    )
    qtbot.addWidget(window)
    monkeypatch.setattr(
        "glider.gui.behavior.annotator.main_window.QMessageBox.question",
        lambda *a, **k: QMessageBox.StandardButton.Yes,
    )
    return window, ann


def test_removing_a_behavior_unbinds_its_clips(qtbot, tmp_path, monkeypatch):
    window, ann = _window(qtbot, tmp_path, monkeypatch)
    assert window._label_for_index(0) == "groom"

    window._remove_behavior("groom")

    assert window._label_for_index(0) == ""
    # A trim change afterwards has no zone to write the removed label back to.
    window._persist_current_trim()
    assert list(AnnotationStore.load_csv(ann)) == []


def test_the_annotator_escape_is_window_scoped(qtbot, tmp_path, monkeypatch):
    from PySide6.QtGui import QKeySequence, QShortcut

    window, _ = _window(qtbot, tmp_path, monkeypatch)
    escapes = [
        s for s in window.findChildren(QShortcut) if s.key() == QKeySequence(Qt.Key.Key_Escape)
    ]
    assert escapes
    assert all(s.context() == Qt.ShortcutContext.WindowShortcut for s in escapes)


def test_resume_keeps_another_animals_overlapping_zone(tmp_path):
    from glider.gui.behavior.annotator.app import merge_queue_with_labelled

    video = tmp_path / "pair.mp4"
    ann = tmp_path / "pair_annotations.csv"
    store = AnnotationStore()
    store.add(BehaviorZone("groom", 0, 10, individual=1))
    store.save_csv(ann)
    queued = [ProposedClip(0, 5, 0, 10, 0.5, str(video), individual=0)]

    merged = merge_queue_with_labelled(queued, {video: ann}, 30.0)

    assert [c.individual for c in merged] == [0, 1]


def test_render_more_skips_a_session_that_yields_nothing(tmp_path, monkeypatch):
    from glider.gui.behavior.annotator import app

    good, bad = Path(tmp_path / "good.mp4"), Path(tmp_path / "bad.mp4")

    def propose(csvs, video, **kwargs):
        if video == bad:
            raise ValueError("pose CSV is shorter than the window")
        return [ProposedClip(0, 5, 0, 10, 0.5, str(video))]

    monkeypatch.setattr(app, "propose_clips_for_animal", propose)
    sampler = app.make_more_sampler([(good, good), (bad, bad)])

    clips = sampler(4)

    assert {c.video_path for c in clips} == {str(good)}
    assert [v for v, _ in sampler.skipped] == [bad]


def test_render_more_still_raises_when_every_session_fails(tmp_path, monkeypatch):
    from glider.gui.behavior.annotator import app

    def propose(csvs, video, **kwargs):
        raise ValueError("nothing")

    monkeypatch.setattr(app, "propose_clips_for_animal", propose)
    sampler = app.make_more_sampler([(tmp_path / "a.mp4", tmp_path / "a.csv")])
    with pytest.raises(ValueError):
        sampler(2)


def test_a_failing_sampler_is_reported_not_swallowed(qtbot, tmp_path, monkeypatch):
    window, _ = _window(qtbot, tmp_path, monkeypatch)
    warned = []
    monkeypatch.setattr(
        "glider.gui.behavior.annotator.main_window.QMessageBox.warning",
        lambda *a, **k: warned.append(a),
    )

    def broken(n):
        raise ValueError("no windows")

    window._clip_sampler = broken
    window._render_more_clips(3)

    assert warned

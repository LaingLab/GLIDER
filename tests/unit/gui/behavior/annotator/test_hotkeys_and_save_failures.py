"""Hotkeys that collide with the window's own keys, and save failures that
must not be forgotten when another video saves fine."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QMessageBox  # noqa: E402

from glider.analysis.behavior.annotations import AnnotationStore  # noqa: E402
from glider.analysis.behavior.vocabulary import Behavior, Vocabulary  # noqa: E402
from glider.gui.behavior.annotator import main_window as mw  # noqa: E402
from glider.gui.behavior.annotator.main_window import AnnotatorWindow  # noqa: E402
from glider.gui.behavior.annotator.sampler import ProposedClip  # noqa: E402


def _window(tmp_path, qtbot, *, vocab=None, names=("alpha",)):
    meta, clips = {}, []
    for i, name in enumerate(names):
        video = tmp_path / f"{name}.mp4"
        ann = tmp_path / f"{name}_annotations.csv"
        AnnotationStore().save_csv(ann)
        meta[video] = ann
        clips.append(ProposedClip(i, 25, 10, 40, 1.0, str(video)))
    w = AnnotatorWindow(clips=clips, videos_meta=meta, vocab=vocab)
    qtbot.addWidget(w)
    return w


def _behavior_shortcut(w, key):
    for sc in w._behavior_shortcuts:
        if sc.key().toString().lower() == key:
            return sc
    raise AssertionError(f"no behavior shortcut on {key!r}")


class TestHotkeysThatShadowTheWindowsOwn:
    def test_the_next_free_hotkey_skips_the_windows_keys(self):
        vocab = Vocabulary([Behavior(name=f"b{c}", hotkey=c) for c in "1234567890abcdefghijkl"])
        assert mw._next_free_hotkey(vocab) == "o"  # not m, not n

    def test_a_typed_reserved_key_is_refused(self, tmp_path, qtbot, monkeypatch):
        warned = []
        monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: warned.append(a[2]))
        w = _window(tmp_path, qtbot)
        w.add_name.setText("mount")
        w.add_hotkey.setText("m")
        w._on_add_behavior()
        assert "mount" not in w.vocab
        assert warned and "multi-behavior" in warned[0]

    def test_a_vocabulary_binding_wins_and_is_reported(self, tmp_path, qtbot, monkeypatch):
        shown = []
        monkeypatch.setattr(
            AnnotatorWindow, "_warn_hotkey_clashes", lambda self, c: shown.append(dict(c))
        )
        vocab = Vocabulary([Behavior(name="mount", hotkey="m"), Behavior("dig", "1")])
        w = _window(tmp_path, qtbot, vocab=vocab)

        assert shown == [{"m": "mount"}]
        # The window's own M is off, so the key is not ambiguous to Qt...
        assert not w._transport_shortcuts["m"].isEnabled()
        assert w._transport_shortcuts["u"].isEnabled()
        # ...and pressing it applies the behavior the sidebar shows on it.
        _behavior_shortcut(w, "m").activated.emit()
        store = w.stores[Path(w.clips[0].video_path)]
        assert [z.behavior for z in store] == ["mount"]

    def test_the_clash_is_reported_once_not_on_every_rebuild(self, tmp_path, qtbot, monkeypatch):
        shown = []
        monkeypatch.setattr(
            AnnotatorWindow, "_warn_hotkey_clashes", lambda self, c: shown.append(dict(c))
        )
        vocab = Vocabulary([Behavior(name="mount", hotkey="M")])
        w = _window(tmp_path, qtbot, vocab=vocab)
        w._rebuild_behavior_shortcuts()
        assert len(shown) == 1

    def test_the_warning_names_the_key_and_does_not_block(self, tmp_path, qtbot):
        vocab = Vocabulary([Behavior(name="mount", hotkey="m")])
        w = _window(tmp_path, qtbot, vocab=vocab)
        box = w._hotkey_clash_box
        assert box.isVisible() and not box.isModal()
        assert "'mount'" in box.text() and "multi-behavior" in box.text()
        box.close()

    def test_removing_the_clash_gives_the_key_back(self, tmp_path, qtbot, monkeypatch):
        monkeypatch.setattr(AnnotatorWindow, "_warn_hotkey_clashes", lambda self, c: None)
        vocab = Vocabulary([Behavior(name="mount", hotkey="m")])
        w = _window(tmp_path, qtbot, vocab=vocab)
        w.vocab.remove("mount")
        w._rebuild_behavior_shortcuts()
        assert w._transport_shortcuts["m"].isEnabled()


class TestSaveFailuresAreRememberedPerVideo:
    def _fail_saves_of(self, monkeypatch, bad_path):
        real = AnnotationStore.save_csv

        def save_csv(store, path):
            if Path(path) == bad_path:
                raise OSError("disk full")
            return real(store, path)

        monkeypatch.setattr(AnnotationStore, "save_csv", save_csv)

    def test_a_later_successful_save_does_not_hide_an_earlier_failure(
        self, tmp_path, qtbot, monkeypatch
    ):
        w = _window(tmp_path, qtbot, names=("alpha", "beta"))
        alpha, beta = tmp_path / "alpha.mp4", tmp_path / "beta.mp4"
        self._fail_saves_of(monkeypatch, w.videos_meta[alpha])

        assert w._save_annotations_for_video(alpha) is False
        assert w._save_annotations_for_video(beta) is True

        assert alpha in w._save_failures
        # Still on alpha's clip: its failure is what the header shows...
        assert "save failed: disk full" in w.save_indicator.text()
        # ...and on beta's, alpha's unwritten labels are still flagged.
        w._go(+1)
        assert "1 other video(s) not saved" in w.save_indicator.text()
        assert "alpha_annotations.csv: disk full" in w._save_failure_text()

    def test_a_retry_that_succeeds_clears_it(self, tmp_path, qtbot, monkeypatch):
        w = _window(tmp_path, qtbot, names=("alpha",))
        alpha = tmp_path / "alpha.mp4"
        self._fail_saves_of(monkeypatch, w.videos_meta[alpha])
        w._save_annotations_for_video(alpha)
        monkeypatch.undo()
        assert w._save_annotations_for_video(alpha) is True
        assert not w._save_failures
        assert w.save_indicator.text().startswith("saved")

"""LL-110: embedded editors survive Escape; zone editor draw/resize/load; vocabulary merge."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF, QSettings, QSize, Qt
from PySide6.QtGui import QKeyEvent, QMouseEvent, QResizeEvent
from PySide6.QtWidgets import QMessageBox

from glider.core.vocabulary import Vocabulary, load, save
from glider.gui.dialogs.lab_setup_dialog import LabSetupDialog
from glider.gui.dialogs.zone_dialog import ZoneDialog
from glider.vision.zones import ZoneConfiguration


@pytest.fixture(autouse=True)
def library_dir(tmp_path, monkeypatch):
    from glider.core.config import get_config

    path = tmp_path / "library"
    path.mkdir()
    monkeypatch.setattr(get_config().paths, "library_dir", path)
    return path


@pytest.fixture
def settings(tmp_path):
    return QSettings(str(tmp_path / "zones.ini"), QSettings.Format.IniFormat)


def _escape(widget):
    widget.keyPressEvent(
        QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
    )


def _zone_editor(qtbot, settings, *, embed=True, config=None):
    config = config if config is not None else ZoneConfiguration()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    dialog = ZoneDialog(None, config, frame=frame, settings=settings)
    if embed:
        dialog.embed()
    qtbot.addWidget(dialog)
    return dialog


def _click(widget, x, y):
    pos = QPointF(x, y)
    for kind in (QMouseEvent.Type.MouseButtonPress, QMouseEvent.Type.MouseButtonRelease):
        event = QMouseEvent(
            kind,
            pos,
            widget.mapToGlobal(pos),
            Qt.MouseButton.LeftButton,
            (
                Qt.MouseButton.NoButton
                if kind == QMouseEvent.Type.MouseButtonRelease
                else Qt.MouseButton.LeftButton
            ),
            Qt.KeyboardModifier.NoModifier,
        )
        (
            widget.mousePressEvent
            if kind == QMouseEvent.Type.MouseButtonPress
            else widget.mouseReleaseEvent
        )(event)


# -- Escape -------------------------------------------------------------------------------


def test_escape_does_not_hide_the_embedded_zone_editor(qtbot, settings):
    editor = _zone_editor(qtbot, settings)
    editor.show()
    _escape(editor)
    assert editor.isVisible()


def test_escape_does_not_hide_the_embedded_lab_vocabulary(qtbot):
    form = LabSetupDialog().embed()
    qtbot.addWidget(form)
    form.show()
    _escape(form)
    assert form.isVisible()


def test_escape_still_closes_the_lab_setup_dialog(qtbot):
    form = LabSetupDialog()
    qtbot.addWidget(form)
    form.show()
    _escape(form)
    assert not form.isVisible()


def test_escape_does_not_hide_the_embedded_plugin_browser(qtbot):
    from glider.gui.dialogs.plugin_manager_dialog import PluginManagerDialog
    from glider.plugins.registry import ResolvedIndex

    browser = PluginManagerDialog(ResolvedIndex(plugins=[]), {}).embed()
    qtbot.addWidget(browser)
    browser.show()
    _escape(browser)
    assert browser.isVisible()


# -- zone editor --------------------------------------------------------------------------


def test_a_resize_while_drawing_keeps_points_on_the_same_image_pixels(qtbot, settings):
    editor = _zone_editor(qtbot, settings, embed=False)
    preview = editor._preview
    preview.resize(640, 480)
    preview._update_display()
    preview.set_drawing_mode(True)
    preview._points.append(QPoint(320, 240))
    before = preview._widget_to_image_coords(preview._points[0])

    old = preview.size()
    preview.resize(1280, 960)
    preview.resizeEvent(QResizeEvent(QSize(1280, 960), old))

    assert preview._image_rect[2] == 1280
    after = preview._widget_to_image_coords(preview._points[0])
    assert after == pytest.approx(before, abs=1)


def test_enter_in_the_name_box_adds_the_drawn_zone(qtbot, settings):
    editor = _zone_editor(qtbot, settings, embed=False)
    editor.show()
    preview = editor._preview
    preview.resize(640, 480)
    preview._update_display()
    editor._draw_btn.setChecked(True)
    _click(preview, 100, 100)
    _click(preview, 200, 200)
    assert editor._pending_zone is not None

    editor._name_edit.setFocus()
    qtbot.keyClick(editor._name_edit, Qt.Key.Key_Return)

    assert [z.name for z in editor.get_zone_configuration().zones] == ["Zone 1"]
    assert not editor._draw_btn.isChecked()  # Enter did not re-arm drawing


def test_ok_with_a_drawn_but_unadded_zone_offers_to_add_it(qtbot, settings, monkeypatch):
    editor = _zone_editor(qtbot, settings, embed=False)
    preview = editor._preview
    preview.resize(640, 480)
    preview._update_display()
    editor._draw_btn.setChecked(True)
    _click(preview, 100, 100)
    _click(preview, 200, 200)
    asked = []

    def answer(*args, **kwargs):
        asked.append(args)
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr("glider.gui.dialogs.zone_dialog.QMessageBox.question", answer)
    editor.accept()

    assert asked
    assert len(editor.get_zone_configuration().zones) == 1


def test_load_keeps_the_resolution_of_the_frame_on_screen(qtbot, settings, tmp_path, monkeypatch):
    other = ZoneConfiguration()
    other.config_width, other.config_height = 1920, 1080
    path = tmp_path / "zones.json"
    other.save(path)
    config = ZoneConfiguration()
    config.config_width, config.config_height = 640, 480
    editor = _zone_editor(qtbot, settings, embed=False, config=config)
    monkeypatch.setattr(
        "glider.gui.dialogs.zone_dialog.QFileDialog.getOpenFileName",
        lambda *a, **k: (str(path), ""),
    )
    monkeypatch.setattr(
        "glider.gui.dialogs.zone_dialog.QMessageBox.information", lambda *a, **k: None
    )

    editor._load_config()

    assert (config.config_width, config.config_height) == (640, 480)
    assert json.loads(path.read_text())["config_width"] == 1920  # the file is untouched


# -- vocabulary ---------------------------------------------------------------------------


def test_saving_the_embedded_vocabulary_keeps_terms_learned_since(qtbot, library_dir):
    save(Vocabulary(groups=["Control"]), library_dir)
    form = LabSetupDialog().embed()
    qtbot.addWidget(form)

    # The Animals page learns a group while the Vocabulary page sits built.
    learned = load(library_dir)
    learned.add("groups", "Treated")
    save(learned, library_dir)

    form.vocabulary.add("strains", "C57BL/6")
    form._on_done()

    on_disk = load(library_dir)
    assert on_disk.get("groups") == ["Control", "Treated"]
    assert on_disk.get("strains") == ["C57BL/6"]


def test_a_term_removed_on_the_form_stays_removed(qtbot, library_dir):
    save(Vocabulary(groups=["Control", "Old"]), library_dir)
    form = LabSetupDialog().embed()
    qtbot.addWidget(form)

    form.vocabulary.remove("groups", "Old")
    form._on_done()

    assert load(library_dir).get("groups") == ["Control"]

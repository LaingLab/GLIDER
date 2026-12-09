"""The kiosk's finger-sized pin picker (LL-70)."""

from __future__ import annotations

import pytest

from glider.gui.runner.pin_picker import PinPickerDialog

pytestmark = pytest.mark.usefixtures("qtbot")


def _picker(qtbot, roles=None, options=(2, 3, 4, 5), owners=None):
    dialog = PinPickerDialog(
        "House light", roles or {"output": 2}, list(options), owners or {3: "Pump"}, "digital"
    )
    qtbot.addWidget(dialog)
    dialog.resize(800, 480)
    return dialog


def test_offers_each_pin_finger_sized_with_the_current_one_checked(qtbot):
    dialog = _picker(qtbot)
    buttons = dialog.pin_buttons()
    assert list(buttons) == [2, 3, 4, 5]
    assert buttons[2].isChecked()
    for button in buttons.values():
        assert button.minimumWidth() >= 64 and button.minimumHeight() >= 52


def test_a_taken_pin_is_greyed_with_its_holder(qtbot):
    dialog = _picker(qtbot)
    taken = dialog.pin_buttons()[3]
    assert not taken.isEnabled()
    assert taken.text() == "3\nPump"
    assert not dialog.choose(3)
    assert dialog.new_pins() == {"output": 2}


def test_save_waits_for_a_change(qtbot):
    dialog = _picker(qtbot)
    assert not dialog._save.isEnabled()
    assert dialog.choose(4)
    assert dialog.new_pins() == {"output": 4}
    assert dialog.changed() and dialog._save.isEnabled()
    assert "2 → 4" in dialog._hint.text()
    dialog.choose(2)
    assert not dialog._save.isEnabled()


def test_a_pin_off_the_list_is_refused(qtbot):
    assert not _picker(qtbot).choose(13)


def test_a_multi_pin_device_picks_per_role_and_not_twice(qtbot):
    dialog = _picker(qtbot, roles={"step": 2, "dir": 4}, owners={})
    assert set(dialog._role_buttons) == {"step", "dir"}
    # Its own other role holds pin 4 while "step" is being picked.
    assert not dialog.pin_buttons()[4].isEnabled()
    assert dialog.pin_buttons()[4].text() == "4\nits dir"
    dialog.select_role("dir")
    assert dialog.pin_buttons()[4].isChecked()
    assert dialog.choose(5)
    assert dialog.new_pins() == {"step": 2, "dir": 5}


def test_cancel_and_save_are_touch_height(qtbot):
    dialog = _picker(qtbot)
    assert dialog._cancel.minimumHeight() >= 54
    assert dialog._save.minimumHeight() >= 54

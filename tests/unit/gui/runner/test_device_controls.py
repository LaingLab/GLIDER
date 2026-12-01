"""Generated runner controls: one widget per action, chosen from value_spec.

Confirms the action-keyed factory renders the right widget per kind, dispatches
by action name (so any device works), commits sliders on release (not per tick),
and skips redundant primitives (On/Off/Toggle -> one switch).
"""

from types import SimpleNamespace

import pytest

from glider.hal.value_spec import KIND_SWITCH, KIND_WHOLE, ActionValueSpec

pytestmark = pytest.mark.usefixtures("qtbot")


def _dev(specs: dict, device_type="X"):
    """Fake device: specs maps action name -> ActionValueSpec or None."""
    actions = {name: (lambda *a: None) for name in specs}
    return SimpleNamespace(
        device_type=device_type,
        actions=actions,
        value_spec=lambda name: specs.get(name),
    )


def _hw(devices):
    return SimpleNamespace(devices=devices)


def _widget(w, dev_id, action):
    from glider.gui.runner.device_controls import RunnerDeviceControls  # noqa: F401

    w.refresh()
    return w._widgets[(dev_id, action)]


def _controls(devices):
    from glider.gui.runner.device_controls import RunnerDeviceControls

    w = RunnerDeviceControls(_hw(devices))
    return w


def test_switch_action_renders_a_switch_and_emits_bool(qtbot):
    dev = _dev({"set": ActionValueSpec(KIND_SWITCH, 0, 1), "on": None, "off": None, "toggle": None})
    w = _controls({"d1": dev})
    qtbot.addWidget(w)
    switch = _widget(w, "d1", "set")["switch"]
    with qtbot.waitSignal(w.action_write_requested) as sig:
        switch.click()  # unchecked -> checked
    assert sig.args == ["d1", "set", True]
    # On/Off/Toggle are subsumed by the switch — not rendered.
    assert ("d1", "on") not in w._widgets
    assert ("d1", "toggle") not in w._widgets


def test_whole_action_renders_slider_and_commits_on_release(qtbot):
    dev = _dev({"set": ActionValueSpec(KIND_WHOLE, 0, 4095)})
    w = _controls({"p1": dev})
    qtbot.addWidget(w)
    widgets = _widget(w, "p1", "set")
    slider = widgets["slider"]
    writes = []
    w.action_write_requested.connect(lambda *a: writes.append(a))
    slider.setSliderDown(True)  # the handle is held: a drag
    slider.setValue(3000)  # dragging updates readout but must NOT emit
    assert widgets["spin"].value() == 3000
    assert writes == []
    slider.setSliderDown(False)  # release commits (emits sliderReleased)
    assert writes == [("p1", "set", 3000)]


def test_slider_track_tap_commits_the_value_it_shows(qtbot):
    """A tap on the groove page-steps without the handle ever being pressed, so
    no sliderReleased follows; the write must still be sent (LL-108)."""
    from PySide6.QtWidgets import QAbstractSlider

    dev = _dev({"set": ActionValueSpec(KIND_WHOLE, 0, 255)})
    w = _controls({"p1": dev})
    qtbot.addWidget(w)
    widgets = _widget(w, "p1", "set")
    slider = widgets["slider"]
    writes = []
    w.action_write_requested.connect(lambda *a: writes.append(a))
    slider.triggerAction(QAbstractSlider.SliderAction.SliderPageStepAdd)
    assert widgets["spin"].value() == slider.value() > 0
    assert writes == [("p1", "set", slider.value())]


def test_rebuilt_switch_reads_the_device_state(qtbot):
    """refresh() runs every time the Control tab is shown; a switch rebuilt
    reading OFF beside an ON output turned the next tap into another ON."""
    dev = _dev({"set": ActionValueSpec(KIND_SWITCH, 0, 1)})
    dev._state = True
    w = _controls({"d1": dev})
    qtbot.addWidget(w)
    switch = _widget(w, "d1", "set")["switch"]
    assert switch.isChecked() and switch.text() == "ON"
    with qtbot.waitSignal(w.action_write_requested) as sig:
        switch.click()
    assert sig.args == ["d1", "set", False]


def test_switch_follows_the_device_when_it_is_driven_elsewhere(qtbot):
    """Stop (or the flow) drives the output low: the switch must follow, quietly."""
    dev = _dev({"set": ActionValueSpec(KIND_SWITCH, 0, 1)})
    dev._state = True
    w = _controls({"d1": dev})
    qtbot.addWidget(w)
    switch = _widget(w, "d1", "set")["switch"]
    assert switch.isChecked()
    writes = []
    w.action_write_requested.connect(lambda *a: writes.append(a))
    dev._state = False
    w.update_state("READY")  # leaving a run repaints from the devices
    assert not switch.isChecked() and switch.text() == "OFF"
    assert writes == []


def test_slider_is_seeded_from_the_device_value(qtbot):
    dev = _dev({"set": ActionValueSpec(KIND_WHOLE, 0, 255)})
    dev._value = 200
    w = _controls({"p1": dev})
    qtbot.addWidget(w)
    widgets = _widget(w, "p1", "set")
    assert widgets["slider"].value() == 200 and widgets["spin"].value() == 200
    # A failed write reverts to what the device holds, not the range minimum.
    widgets["spin"].setValue(10)
    w.on_action_failed("p1", "set", "boom")
    assert widgets["spin"].value() == 200


def test_spinbox_precise_entry_emits(qtbot):
    dev = _dev({"set": ActionValueSpec(KIND_WHOLE, 0, 4095)})
    w = _controls({"p1": dev})
    qtbot.addWidget(w)
    spin = _widget(w, "p1", "set")["spin"]
    spin.setValue(1234)
    with qtbot.waitSignal(w.action_write_requested) as sig:
        spin.editingFinished.emit()
    assert sig.args == ["p1", "set", 1234]


def test_huge_range_falls_back_to_entry_only(qtbot):
    dev = _dev({"set": ActionValueSpec(KIND_WHOLE, 0, 10_000_000)})
    w = _controls({"p1": dev})
    qtbot.addWidget(w)
    widgets = _widget(w, "p1", "set")
    assert widgets["slider"] is None  # slider suppressed; spin box remains
    assert widgets["spin"].maximum() == 10_000_000


def test_no_value_action_renders_a_command_button(qtbot):
    dev = _dev({"stop": None, "energize": None})
    w = _controls({"m1": dev})
    qtbot.addWidget(w)
    btn = _widget(w, "m1", "stop")["button"]
    with qtbot.waitSignal(w.action_fire_requested) as sig:
        btn.click()
    assert sig.args == ["m1", "stop"]


def test_read_action_renders_read_button_and_updates_label(qtbot):
    dev = _dev({"read": None}, device_type="AnalogInput")
    w = _controls({"a1": dev})
    qtbot.addWidget(w)
    read_btn = _widget(w, "a1", "read")["read"]
    with qtbot.waitSignal(w.read_requested) as sig:
        read_btn.click()
    assert sig.args == ["a1", "read"]
    w.set_read_value("a1", "read", "512")
    assert w._value_labels[("a1", "read")].text() == "512"


def test_read_action_with_whole_spec_still_renders_a_read_button(qtbot):
    # AnalogInput's "read" carries a whole-number spec (its reading range, used
    # by nodes). It must render as a Read button, not a write slider that would
    # call read() with an argument. Regression for the ordering bug.
    dev = _dev({"read": ActionValueSpec(KIND_WHOLE, 0, 1023)}, device_type="AnalogInput")
    w = _controls({"a1": dev})
    qtbot.addWidget(w)
    roles = _widget(w, "a1", "read")
    assert "read" in roles and "slider" not in roles
    with qtbot.waitSignal(w.read_requested) as sig:
        roles["read"].click()
    assert sig.args == ["a1", "read"]


def test_custom_device_gets_controls_automatically(qtbot):
    # A device type the old three-family grid would have dropped entirely.
    dev = _dev({"set_rate": ActionValueSpec(KIND_WHOLE, 0, 100, unit="mL/min")}, device_type="Pump")
    w = _controls({"pump": dev})
    qtbot.addWidget(w)
    assert ("pump", "set_rate") in _all_widgets(w)


def test_refresh_rebuilds_cleanly(qtbot):
    dev = _dev({"set": ActionValueSpec(KIND_SWITCH, 0, 1)})
    w = _controls({"d1": dev})
    qtbot.addWidget(w)
    w.refresh()
    w.refresh()
    assert set(w._widgets.keys()) == {("d1", "set")}


def _all_widgets(w):
    w.refresh()
    return w._widgets


# --- status strip + optimistic feedback (polish increment) -------------------


def test_status_strip_shows_persistent_icon_text(qtbot):
    w = _controls({})
    qtbot.addWidget(w)
    assert w._status.isHidden()
    w.show_status("pump failed", level="error")
    assert not w._status.isHidden()
    assert "pump failed" in w._status.text()
    assert "✗" in w._status.text()  # icon, not color alone
    assert w._status.property("level") == "error"
    w.clear_status()
    assert w._status.isHidden()


def test_failed_write_reverts_optimistic_switch_and_shows_status(qtbot):
    dev = _dev({"set": ActionValueSpec(KIND_SWITCH, 0, 1)})
    w = _controls({"d1": dev})
    qtbot.addWidget(w)
    switch = _widget(w, "d1", "set")["switch"]
    switch.click()  # optimistic -> checked (ON)
    assert switch.isChecked() and switch.text() == "ON"
    w.on_action_failed("d1", "set", "set failed: boom")
    assert not switch.isChecked() and switch.text() == "OFF"
    assert "boom" in w._status.text() and not w._status.isHidden()


def test_failed_slider_write_reverts_to_last_confirmed_value(qtbot):
    dev = _dev({"set": ActionValueSpec(KIND_WHOLE, 0, 255)}, device_type="PWMOutput")
    w = _controls({"pwm": dev})
    qtbot.addWidget(w)
    roles = _widget(w, "pwm", "set")
    spin, slider = roles["spin"], roles["slider"]

    # A write of 100 is confirmed by the device.
    w.on_action_succeeded("pwm", "set", 100)

    # The operator moves to 200, but that write fails — the control must snap
    # back to the confirmed 100 rather than imply a set that didn't happen.
    spin.setValue(200)
    slider.setValue(200)
    w.on_action_failed("pwm", "set", "set failed: boom")
    assert spin.value() == 100 and slider.value() == 100
    assert "boom" in w._status.text()

    # A later confirmed write moves the revert target forward.
    w.on_action_succeeded("pwm", "set", 150)
    spin.setValue(50)
    slider.setValue(50)
    w.on_action_failed("pwm", "set", "set failed: again")
    assert spin.value() == 150 and slider.value() == 150


# --- devices with several sensors (RUNNER_READS) -----------------------------


def _sensor_dev(runner_reads, *, extra=None):
    """A pod-like device: two sensor reads and a status read, all no-argument."""

    async def read_hcho():
        return 812

    async def read_beam():
        return 3301

    async def read():
        return "atom=0 pump=0"

    actions = {"read_hcho": read_hcho, "read_beam": read_beam, "read": read, **(extra or {})}
    return SimpleNamespace(
        device_type="VapePodUSB",
        actions=actions,
        value_spec=lambda name: None,
        RUNNER_READS=runner_reads,
    )


def test_without_runner_reads_a_device_still_gets_one_read_row(qtbot):
    dev = _sensor_dev(None)
    w = _controls({"pod": dev})
    qtbot.addWidget(w)
    w.refresh()
    reads = [k for k, v in w._widgets.items() if "read" in v]
    assert reads == [("pod", "read_hcho")]


def test_each_declared_read_gets_its_own_labelled_row(qtbot):
    dev = _sensor_dev({"read_hcho": "Read HCHO (mV)", "read_beam": "Read beam (mV)"})
    w = _controls({"pod": dev})
    qtbot.addWidget(w)
    hcho = _widget(w, "pod", "read_hcho")["read"]
    beam = w._widgets[("pod", "read_beam")]["read"]
    assert (hcho.text(), beam.text()) == ("Read HCHO (mV)", "Read beam (mV)")
    # Undeclared reads are not added on top of a declaration.
    assert ("pod", "read") not in w._widgets
    with qtbot.waitSignal(w.read_requested) as sig:
        beam.click()
    assert sig.args == ["pod", "read_beam"]
    w.set_read_value("pod", "read_beam", "3301")
    assert w._value_labels[("pod", "read_beam")].text() == "3301"
    assert w._value_labels[("pod", "read_hcho")].text() == "—"


def test_a_list_of_reads_is_labelled_from_the_action_names(qtbot):
    dev = _sensor_dev(["read_hcho", "read_beam"])
    w = _controls({"pod": dev})
    qtbot.addWidget(w)
    assert _widget(w, "pod", "read_hcho")["read"].text() == "Read Hcho"


def test_a_declared_read_the_device_lacks_or_that_needs_arguments_is_dropped(qtbot):
    async def read_channel(channel):
        return 0

    dev = _sensor_dev(
        {"read_hcho": "HCHO", "read_gone": "Gone", "read_channel": "Ch"},
        extra={"read_channel": read_channel},
    )
    w = _controls({"pod": dev})
    qtbot.addWidget(w)
    w.refresh()
    reads = sorted(k[1] for k, v in w._widgets.items() if "read" in v)
    assert reads == ["read_hcho"]

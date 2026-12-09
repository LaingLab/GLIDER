"""LL-99: a property form shows what the node will actually do.

* DeviceAction with no saved action showed the bound device's first action,
  while the node held none and failed at run time with "No action specified".
* Output on a PWM device with no saved value showed 0, while the node writes
  its default of 1.

Same lightweight controller as ``test_node_editor_pwm_range.py``.
"""

from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QComboBox, QSpinBox

from glider.gui.panels.node_editor_controller import NodeEditorController
from glider.nodes.experiment_nodes import OutputNode

pytestmark = pytest.mark.usefixtures("qtbot")


class _Device:
    device_type = "BLEStimulator"
    name = "stim"
    actions = {"on": None, "off": None}


class _PWM:
    device_type = "PWMOutput"
    name = "motor"

    def value_spec(self, action):
        return None


def _controller(node_type, dev, node_config, device_id):
    ctrl = NodeEditorController.__new__(NodeEditorController)  # skip heavy __init__
    ctrl._graph_view = SimpleNamespace(
        nodes={"n1": SimpleNamespace(node_type=node_type, _actual_node_type=None)}
    )
    ctrl._session_fn = lambda: SimpleNamespace(get_node=lambda nid: node_config)
    ctrl._hardware_manager = SimpleNamespace(
        devices={device_id: dev}, get_device=lambda i: dev if i == device_id else None
    )
    ctrl._zone_config = None
    ctrl._core = None
    captured: dict = {}
    ctrl._properties_dock = SimpleNamespace(setWidget=lambda w: captured.__setitem__("w", w))
    return ctrl, captured


def _action_combo(widget) -> QComboBox:
    return next(c for c in widget.findChildren(QComboBox) if c.isEditable())


def test_device_action_without_a_saved_action_shows_none(qtbot):
    node_config = SimpleNamespace(device_id="stim1", state={})
    ctrl, captured = _controller("Device Action", _Device(), node_config, "stim1")

    ctrl._update_properties_panel("n1")

    combo = _action_combo(captured["w"])
    assert combo.count() == 2, "the device's actions are still offered"
    assert combo.currentText() == ""


def test_device_action_shows_the_saved_action(qtbot):
    node_config = SimpleNamespace(device_id="stim1", state={"action_name": "off"})
    ctrl, captured = _controller("Device Action", _Device(), node_config, "stim1")

    ctrl._update_properties_panel("n1")

    assert _action_combo(captured["w"]).currentText() == "off"


def test_output_pwm_without_a_saved_value_shows_the_node_default(qtbot):
    node_config = SimpleNamespace(device_id="pwm1", state={})
    ctrl, captured = _controller("Output", _PWM(), node_config, "pwm1")

    ctrl._update_properties_panel("n1")

    spins = [s for s in captured["w"].findChildren(QSpinBox) if s.maximum() == 255]
    assert spins and spins[0].value() == OutputNode().setting_default("value")

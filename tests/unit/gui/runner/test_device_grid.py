"""The kiosk's home-screen device tiles (LL-69) and their pin line (LL-70)."""

from unittest.mock import MagicMock

import pytest

from glider.core.experiment_session import DeviceConfig, ExperimentSession
from glider.gui.runner.device_grid import TILE_HEIGHT, DeviceCardGrid, DeviceTile
from glider.hal.base_board import ConnectionState
from glider.hal.base_device import DigitalOutputDevice
from glider.hal.mock_board import MockBoard

pytestmark = pytest.mark.usefixtures("qtbot")

_EMPTY = "No devices yet. Add a board on the Dashboard › Hardware tab."


def _device(name, pin=13, link=ConnectionState.CONNECTED):
    device = MagicMock(spec=DigitalOutputDevice)
    device.id = name
    device.name = name.replace("_", " ").title()
    device.device_type = "DigitalOutput"
    device._state = True
    device.link_state = link
    device.board = MockBoard()
    device.pins = {"output": pin}
    return device


def _grid(qtbot, core, n=3, width=800):
    devices = {f"dev_{i}": _device(f"dev_{i}", pin=i + 2) for i in range(n)}
    core.hardware_manager.devices = devices
    core.hardware_manager.get_device = devices.get
    grid = DeviceCardGrid(core)
    qtbot.addWidget(grid)
    grid.resize(width, 400)
    grid.show()
    qtbot.waitExposed(grid)
    return grid


def _positions(grid):
    return [grid._grid.getItemPosition(grid._grid.indexOf(t))[:2] for t in grid.tiles().values()]


def test_three_columns_at_800_wide(qtbot, mock_core):
    grid = _grid(qtbot, mock_core, 4)
    assert grid.columns() == 3
    assert _positions(grid) == [(0, 0), (0, 1), (0, 2), (1, 0)]
    assert list(grid.tiles()) == ["dev_0", "dev_1", "dev_2", "dev_3"]


def test_two_columns_on_a_480_portrait_screen(qtbot, mock_core):
    grid = _grid(qtbot, mock_core, 3, width=460)
    assert grid.columns() == 2
    assert _positions(grid) == [(0, 0), (0, 1), (1, 0)]
    grid.resize(800, 400)
    qtbot.waitUntil(lambda: grid.columns() == 3)
    assert _positions(grid) == [(0, 0), (0, 1), (0, 2)]


def test_refresh_rebuilds_without_leaving_stale_tiles(qtbot, mock_core):
    grid = _grid(qtbot, mock_core, 3)
    del mock_core.hardware_manager.devices["dev_1"]
    grid.refresh_devices()
    assert list(grid.tiles()) == ["dev_0", "dev_2"]
    assert _positions(grid) == [(0, 0), (0, 1)]


def test_empty_state_names_the_hardware_tab(qtbot, mock_core):
    grid = _grid(qtbot, mock_core, 0)
    assert grid._empty.text() == _EMPTY
    assert grid._empty.isVisibleTo(grid)
    assert grid.tiles() == {}
    mock_core.hardware_manager.devices = {"d": _device("d")}
    grid.refresh_devices()
    assert not grid._empty.isVisibleTo(grid)


def test_a_tile_shows_name_link_value_and_pin(qtbot, mock_core):
    grid = _grid(qtbot, mock_core, 1)
    tile = grid.tiles()["dev_0"]
    assert isinstance(tile, DeviceTile) and tile.property("deviceTile") is True
    assert tile.height() == TILE_HEIGHT
    assert tile.name_label.text() == "Dev 0"
    assert tile.link_label.text() == "●  Connected"
    assert tile.value_label.text() == "HIGH"
    assert tile.pin_label.text() == "Pin 2 · tap to change"


@pytest.mark.parametrize(
    ("link", "word", "level"),
    [
        (ConnectionState.CONNECTED, "Connected", "ok"),
        (ConnectionState.RECONNECTING, "Reconnecting…", "warn"),
        (ConnectionState.DISCONNECTED, "Disconnected", "error"),
        (None, "Unknown", "unknown"),
    ],
)
def test_the_link_is_text_and_colour(qtbot, mock_core, link, word, level):
    grid = _grid(qtbot, mock_core, 1)
    mock_core.hardware_manager.devices["dev_0"].link_state = link
    grid.update_states()
    tile = grid.tiles()["dev_0"]
    assert tile.link_label.text() == f"●  {word}"
    # The rim and the word both carry it, so the colour is not the only cue.
    assert tile.property("link") == level
    assert tile.link_label.property("link") == level


def test_a_drop_and_a_reconnect_repaint_in_place(qtbot, mock_core):
    """MainWindow forwards every link change to update_states."""
    grid = _grid(qtbot, mock_core, 1)
    tile = grid.tiles()["dev_0"]
    device = mock_core.hardware_manager.devices["dev_0"]
    device.link_state = ConnectionState.DISCONNECTED
    grid.update_states()
    assert grid.tiles()["dev_0"] is tile
    assert tile.link_label.text() == "●  Disconnected"
    device.link_state = ConnectionState.CONNECTED
    grid.update_states()
    assert tile.link_label.text() == "●  Connected"


def test_state_poll_runs_only_while_live(qtbot, mock_core):
    grid = _grid(qtbot, mock_core, 1)
    tile = grid.tiles()["dev_0"]
    grid.set_live(True)
    assert grid._poll.isActive()
    assert grid._poll.interval() > 0
    mock_core.hardware_manager.devices["dev_0"]._state = False
    grid.set_live(False)  # one last repaint on the way out
    assert not grid._poll.isActive()
    assert tile.value_label.text() == "LOW"


def test_showing_the_grid_repaints_values_set_elsewhere(qtbot, mock_core):
    grid = _grid(qtbot, mock_core, 1)
    grid.hide()
    mock_core.hardware_manager.devices["dev_0"]._state = False
    grid.show()
    assert grid.tiles()["dev_0"].value_label.text() == "LOW"


def test_a_tap_asks_to_change_that_devices_pin(qtbot, mock_core):
    from PySide6.QtCore import Qt

    grid = _grid(qtbot, mock_core, 2)
    with qtbot.waitSignal(grid.tile_tapped) as signal:
        qtbot.mouseClick(grid.tiles()["dev_1"], Qt.MouseButton.LeftButton)
    assert signal.args == ["dev_1"]


def test_locked_tiles_say_why(qtbot, mock_core):
    grid = _grid(qtbot, mock_core, 1)
    grid.set_pins_locked(True)
    assert grid.pins_locked()
    tile = grid.tiles()["dev_0"]
    assert tile.pin_label.text() == "Pin 2 · locked while running"
    assert tile.pin_label.property("locked") is True
    grid.set_pins_locked(False)
    assert tile.pin_label.text() == "Pin 2 · tap to change"


def test_a_pin_changed_here_is_marked_with_the_original(qtbot, mock_core):
    session = ExperimentSession()
    session.hardware.devices.append(
        DeviceConfig("dev_0", "DigitalOutput", "Dev 0", "b", {"output": 7})
    )
    session.metadata.kiosk_edits = {"pins": {"dev_0": {"output": 2}}}
    mock_core.session = session
    grid = _grid(qtbot, mock_core, 1)
    tile = grid.tiles()["dev_0"]
    # The session's pin, not the live device's: it is what the file now says.
    assert tile.pin_label.text() == "Pin 7 · changed here, was 2"
    assert tile.pin_label.property("edited") is True
    grid.set_pins_locked(True)
    assert tile.pin_label.text() == "Pin 7 (was 2) · locked while running"


def test_a_pinless_device_says_so(qtbot, mock_core):
    grid = _grid(qtbot, mock_core, 1)
    mock_core.hardware_manager.devices["dev_0"].pins = {}
    grid.update_states()
    assert grid.tiles()["dev_0"].pin_label.text() == "No pin to change"


def test_the_scroll_area_is_vertical_only(qtbot, mock_core):
    from PySide6.QtCore import Qt

    grid = _grid(qtbot, mock_core, 1)
    assert grid._scroll.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff

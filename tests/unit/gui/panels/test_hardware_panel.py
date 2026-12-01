from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QPushButton

from glider.gui.panels.hardware_panel import HardwarePanel
from glider.hal.base_board import ConnectionState

pytestmark = pytest.mark.usefixtures("qtbot")


def _panel(qtbot, mock_hardware_manager, show_add_buttons=True):
    panel = HardwarePanel(
        mock_hardware_manager,
        session_fn=lambda: None,
        run_async_fn=lambda c: None,
        show_add_buttons=show_add_buttons,
    )
    qtbot.addWidget(panel)
    return panel


def test_add_buttons_shown_by_default(qtbot, mock_hardware_manager):
    panel = _panel(qtbot, mock_hardware_manager)
    texts = [b.text() for b in panel.findChildren(QPushButton)]
    assert "+ Board" in texts
    assert "+ Device" in texts


def test_add_buttons_hidden_when_disabled(qtbot, mock_hardware_manager):
    panel = _panel(qtbot, mock_hardware_manager, show_add_buttons=False)
    assert not any(b.text() in ("+ Board", "+ Device") for b in panel.findChildren(QPushButton))


# --- a link that moves without the hardware map changing ----------------------


class _LinkDevice:
    """A peripheral with a link of its own, on the mock board."""

    device_type = "Maimu"
    name = "Stimulator"
    pins: dict = {}

    def __init__(self, board, state):
        self.board = board
        self.link_state = state
        self._config = SimpleNamespace(settings={"address": "AA:BB"})


def _tree_with_device(qtbot, mock_hardware_manager, state):
    board = next(iter(mock_hardware_manager.boards.values()))
    device = _LinkDevice(board, state)
    mock_hardware_manager.devices = {"stim": device}
    mock_hardware_manager.get_device = lambda dev_id: device if dev_id == "stim" else None
    panel = _panel(qtbot, mock_hardware_manager)
    panel.refresh_tree()
    return panel, device


def _status_words(panel):
    tree = panel._hardware_tree
    return [
        tree.topLevelItem(b).child(c).text(2)
        for b in range(tree.topLevelItemCount())
        for c in range(tree.topLevelItem(b).childCount())
    ]


def test_refresh_link_states_repaints_the_status_column(qtbot, mock_hardware_manager):
    """The documented behaviour: a dropped peripheral's row moves to Disconnected."""
    panel, device = _tree_with_device(qtbot, mock_hardware_manager, ConnectionState.CONNECTED)
    assert _status_words(panel) == ["Ready"]

    device.link_state = ConnectionState.DISCONNECTED
    panel.refresh_link_states()

    assert _status_words(panel) == ["Disconnected"]


def test_refresh_link_states_does_not_announce_a_hardware_change(qtbot, mock_hardware_manager):
    """hardware_changed fans out to a full Device Control panel rebuild, which
    would clear the combo and any argument values typed into it. A link moving
    is not a change to the hardware map."""
    panel, device = _tree_with_device(qtbot, mock_hardware_manager, ConnectionState.CONNECTED)
    emitted = []
    panel.hardware_changed.connect(lambda: emitted.append(True))

    device.link_state = ConnectionState.RECONNECTING
    panel.refresh_link_states()

    assert emitted == []
    assert _status_words(panel) == ["Reconnecting…"]


# --- the Pi's lock: the hardware map is read-only while the graph is locked ---


def _menu_texts(panel, capture_menu_exec, item):
    """Open the tree's context menu on ``item`` and return the action texts."""
    from glider.gui.panels import hardware_panel

    captured: list[str] = []
    capture_menu_exec(
        hardware_panel, lambda menu, *a, **k: captured.extend(x.text() for x in menu.actions())
    )
    tree = panel._hardware_tree
    panel._on_hardware_context_menu(tree.visualItemRect(item).center())
    return captured


def test_set_editable_false_hides_the_add_row_and_reshows_it(qtbot, mock_hardware_manager):
    panel = _panel(qtbot, mock_hardware_manager)
    panel.show()
    add_board = next(b for b in panel.findChildren(QPushButton) if b.text() == "+ Board")
    assert add_board.isVisible()

    panel.set_editable(False)
    assert not add_board.isVisible()

    panel.set_editable(True)
    assert add_board.isVisible()


def test_set_editable_is_a_no_op_without_the_add_row(qtbot, mock_hardware_manager):
    panel = _panel(qtbot, mock_hardware_manager, show_add_buttons=False)
    panel.set_editable(False)
    panel.set_editable(True)


def test_locked_board_menu_keeps_connect_and_drops_edit_remove(
    qtbot, mock_hardware_manager, capture_menu_exec
):
    panel = _panel(qtbot, mock_hardware_manager)
    panel.show()
    panel.refresh_tree()
    board_item = panel._hardware_tree.topLevelItem(0)

    editable = _menu_texts(panel, capture_menu_exec, board_item)
    assert {"Connect", "Disconnect", "Edit Board", "Remove Board"} <= set(editable)

    panel.set_editable(False)
    locked = _menu_texts(panel, capture_menu_exec, board_item)
    assert "Connect" in locked and "Disconnect" in locked
    assert "Edit Board" not in locked and "Remove Board" not in locked

    panel.set_editable(True)
    assert "Remove Board" in _menu_texts(panel, capture_menu_exec, board_item)


def test_locked_device_menu_has_no_edit_or_remove(qtbot, mock_hardware_manager, capture_menu_exec):
    panel, _ = _tree_with_device(qtbot, mock_hardware_manager, ConnectionState.CONNECTED)
    panel.show()
    device_item = panel._hardware_tree.topLevelItem(0).child(0)

    assert _menu_texts(panel, capture_menu_exec, device_item) == ["Edit Device", "Remove Device"]

    panel.set_editable(False)
    assert _menu_texts(panel, capture_menu_exec, device_item) == []


# --- LL-108: run-time Connect / Disconnect, board ports, moving a pin --------


def test_board_menu_withholds_connect_and_disconnect_during_a_run(
    qtbot, mock_hardware_manager, capture_menu_exec
):
    panel = _panel(qtbot, mock_hardware_manager)
    panel.show()
    panel.refresh_tree()
    board_item = panel._hardware_tree.topLevelItem(0)

    panel.set_run_live(True)
    live = _menu_texts(panel, capture_menu_exec, board_item)
    assert "Connect" not in live and "Disconnect" not in live

    panel.set_run_live(False)
    assert {"Connect", "Disconnect"} <= set(_menu_texts(panel, capture_menu_exec, board_item))


def test_board_settings_save_writes_the_port_to_the_session(qtbot, monkeypatch):
    """It used to reach for session.boards / board_config.config, which do not
    exist: the AttributeError left the port unsaved and the Pi never connected."""
    from PySide6.QtWidgets import QComboBox, QDialog

    from glider.core.experiment_session import BoardConfig, ExperimentSession
    from glider.core.hardware_manager import HardwareManager
    from glider.gui.panels import hardware_panel
    from glider.hal.mock_board import MockBoard

    session = ExperimentSession()
    session.add_board(BoardConfig(id="b1", driver_type="mock", port="OLD"))
    session.add_board(BoardConfig(id="b2", driver_type="mock", port="OLD2"))
    manager = HardwareManager()
    for board_id, port in (("b1", "OLD"), ("b2", "OLD2")):
        board = MockBoard(port=port)
        board._id = board_id
        manager._boards[board_id] = board

    class _SaveDialog(QDialog):
        def exec(self):
            for combo in self.findChildren(QComboBox):
                combo.setCurrentText(combo.currentText() + "_NEW")
            return QDialog.DialogCode.Accepted

    monkeypatch.setattr(hardware_panel, "QDialog", _SaveDialog)
    panel = HardwarePanel(manager, session_fn=lambda: session, run_async_fn=lambda c: None)
    qtbot.addWidget(panel)
    panel.show_board_settings_dialog()

    assert session.get_board("b1").port == "OLD_NEW"
    assert session.get_board("b2").port == "OLD2_NEW"
    assert manager.boards["b2"]._port == "OLD2_NEW"
    assert session.is_dirty


def _real_manager(monkeypatch):
    from glider.core.hardware_manager import HardwareManager
    from glider.hal.mock_board import MockBoard

    monkeypatch.setitem(HardwareManager._driver_registry, "mock", MockBoard)
    manager = HardwareManager()
    manager.add_board("b1", "mock")
    manager.add_device("led", "DigitalOutput", "b1", pin=5)
    manager.add_device("buzzer", "DigitalOutput", "b1", pin=6)
    return manager


async def test_moving_a_pin_drives_the_old_one_low_first(qtbot, monkeypatch):
    """An output that was ON stayed ON on its old pin, with no device addressing it."""
    manager = _real_manager(monkeypatch)
    board = manager.get_board("b1")
    await board.connect()
    await manager.initialize_device("led")
    led = manager.get_device("led")
    await led.turn_on()
    assert board.get_pin_state(5) is True

    panel = HardwarePanel(manager, session_fn=lambda: None, run_async_fn=lambda c: None)
    qtbot.addWidget(panel)
    await panel._move_device_pins("led", {"output": 7})

    assert board.get_pin_state(5) is False  # old pin safe
    assert led.pins == {"output": 7}
    pins = manager.get_pin_manager("b1")
    assert pins.get_allocation(5) is None
    assert pins.get_allocation(7).device_id == "led"
    assert led.is_initialized  # re-initialised on the new pin


def test_moving_onto_a_pin_in_use_is_refused(qtbot, monkeypatch):
    manager = _real_manager(monkeypatch)
    panel = HardwarePanel(manager, session_fn=lambda: None, run_async_fn=lambda c: None)
    qtbot.addWidget(panel)
    led = manager.get_device("led")
    assert "buzzer" in panel._pin_conflict(led, {"output": 6})
    assert panel._pin_conflict(led, {"output": 5}) is None  # its own pin
    assert panel._pin_conflict(led, {"output": 9}) is None


@pytest.mark.parametrize("state_name", ["RUNNING", "PAUSED", "STOPPING"])
def test_a_live_run_drops_edit_and_remove_on_the_desktop(
    qtbot, mock_hardware_manager, capture_menu_exec, state_name
):
    # LL-92: the desktop never locks the panel, so Remove Board / Remove Device
    # were offered (and worked) under a live run.
    from glider.core.experiment_session import ExperimentSession, SessionState

    session = ExperimentSession()
    panel, _ = _tree_with_device(qtbot, mock_hardware_manager, ConnectionState.CONNECTED)
    panel._session_fn = lambda: session
    panel.show()
    board_item = panel._hardware_tree.topLevelItem(0)
    device_item = board_item.child(0)

    session.state = SessionState[state_name]
    board_menu = _menu_texts(panel, capture_menu_exec, board_item)
    assert "Connect" in board_menu
    assert "Remove Board" not in board_menu and "Edit Board" not in board_menu
    assert _menu_texts(panel, capture_menu_exec, device_item) == []

    session.state = SessionState.READY
    assert "Remove Board" in _menu_texts(panel, capture_menu_exec, board_item)


# --- Add Board / Add Device ids (LL-100) ------------------------------------


def _auto_accept_dialogs(monkeypatch, typed_id: str = "", pin: int = 9):
    """Make Add Board / Add Device accept at once, with *typed_id* in the ID box."""
    from PySide6.QtWidgets import QDialog, QLineEdit, QMessageBox, QSpinBox

    from glider.gui.panels import hardware_panel

    class _AcceptDialog(QDialog):
        def exec(self):
            for edit in self.findChildren(QLineEdit):
                if edit.placeholderText().startswith("e.g."):
                    edit.setText(typed_id)
            for spin in self.findChildren(QSpinBox):
                spin.setValue(pin)
            return QDialog.DialogCode.Accepted

    warnings: list[str] = []
    monkeypatch.setattr(hardware_panel, "QDialog", _AcceptDialog)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    monkeypatch.setattr(QMessageBox, "warning", lambda _p, title, *a, **k: warnings.append(title))
    monkeypatch.setattr(
        QMessageBox, "critical", lambda _p, title, text, *a, **k: warnings.append(text)
    )
    return warnings


def _manager_for_ids(monkeypatch):
    from glider.core.hardware_manager import HardwareManager
    from glider.hal.mock_board import MockBoard

    monkeypatch.setitem(HardwareManager._driver_registry, "telemetrix", MockBoard)
    monkeypatch.setitem(HardwareManager._driver_registry, "mock", MockBoard)
    manager = HardwareManager()
    manager.add_board("board_0", "mock")
    manager.add_board("board_1", "mock")
    manager.add_device("device_0", "DigitalOutput", "board_1", pin=5)
    manager.add_device("device_1", "DigitalOutput", "board_1", pin=6)
    return manager


def _id_panel(qtbot, manager):
    panel = HardwarePanel(manager, session_fn=lambda: None, run_async_fn=lambda c: c.close())
    qtbot.addWidget(panel)
    return panel


async def test_default_board_id_after_a_removal_does_not_replace_a_live_board(qtbot, monkeypatch):
    """board_{len(boards)} was board_1 again once board_0 was removed, and
    replaced the live board_1 with its devices still pointing at it."""
    manager = _manager_for_ids(monkeypatch)
    await manager.remove_board("board_0")
    live = manager.get_board("board_1")
    warnings = _auto_accept_dialogs(monkeypatch)

    _id_panel(qtbot, manager)._on_add_board()

    assert manager.get_board("board_1") is live
    assert set(manager.boards) == {"board_0", "board_1"}
    assert warnings == []


def test_a_typed_board_id_in_use_is_refused(qtbot, monkeypatch):
    manager = _manager_for_ids(monkeypatch)
    live = manager.get_board("board_1")
    warnings = _auto_accept_dialogs(monkeypatch, typed_id="board_1")

    _id_panel(qtbot, manager)._on_add_board()

    assert manager.get_board("board_1") is live
    assert warnings == ["Board ID in use"]


async def test_default_device_id_after_a_removal_does_not_replace_a_live_device(qtbot, monkeypatch):
    """The replaced output was orphaned: Stop drives every device in the
    manager low, and the old one was no longer in it."""
    manager = _manager_for_ids(monkeypatch)
    await manager.remove_device("device_0")
    live = manager.get_device("device_1")
    warnings = _auto_accept_dialogs(monkeypatch, pin=9)

    _id_panel(qtbot, manager)._on_add_device()

    assert manager.get_device("device_1") is live
    assert set(manager.devices) == {"device_0", "device_1"}
    assert manager.get_device("device_0").pins == {"output": 9}
    assert warnings == []


def test_a_typed_device_id_in_use_is_refused(qtbot, monkeypatch):
    manager = _manager_for_ids(monkeypatch)
    live = manager.get_device("device_1")
    warnings = _auto_accept_dialogs(monkeypatch, typed_id="device_1", pin=9)

    _id_panel(qtbot, manager)._on_add_device()

    assert manager.get_device("device_1") is live
    assert warnings == ["Device ID in use"]


def test_a_default_id_skips_ids_only_in_the_session(qtbot, monkeypatch):
    from glider.core.experiment_session import BoardConfig, ExperimentSession

    manager = _manager_for_ids(monkeypatch)
    session = ExperimentSession()
    session.add_board(BoardConfig(id="board_2", driver_type="arduino"))
    _auto_accept_dialogs(monkeypatch)
    panel = HardwarePanel(manager, session_fn=lambda: session, run_async_fn=lambda c: c.close())
    qtbot.addWidget(panel)

    panel._on_add_board()

    assert "board_3" in manager.boards
    assert session.get_board("board_3") is not None

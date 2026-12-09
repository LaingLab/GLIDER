"""The active highlight's linger timer must not touch a node that is gone.

The timer can't be tied to the item (a QGraphicsItem is not a QObject), so a
node deleted, or its file closed, inside the 400 ms linger used to raise
"Internal C++ object (NodeItem) already deleted" from the timer slot.
"""

from __future__ import annotations

import sys

import shiboken6
from PySide6.QtWidgets import QGraphicsScene

from glider.gui.node_graph.node_item import NodeItem


def test_the_linger_timer_ignores_a_deleted_node(qtbot, monkeypatch):
    errors: list = []
    monkeypatch.setattr(sys, "excepthook", lambda *exc: errors.append(exc))

    scene = QGraphicsScene()
    item = NodeItem("n1", "Delay")
    scene.addItem(item)
    item.set_active(True)
    item.set_active(False)  # starts the linger timer
    scene.removeItem(item)
    shiboken6.delete(item)

    qtbot.wait(NodeItem.ACTIVE_LINGER_MS + 200)

    assert errors == []


def test_the_linger_still_clears_a_live_node(qtbot):
    scene = QGraphicsScene()
    item = NodeItem("n1", "Delay")
    scene.addItem(item)
    item.set_active(True)
    item.set_active(False)

    qtbot.waitUntil(lambda: item._active is False, timeout=NodeItem.ACTIVE_LINGER_MS + 1000)

"""The converter child's environment variables (LL-97)."""

from __future__ import annotations

from glider_sleap_nn.env import child_env


def test_the_converter_child_does_not_inherit_glider_python_variables(monkeypatch):
    """GLIDER's PYTHONPATH would put its own packages ahead of the sleap-nn
    environment's in the child."""
    monkeypatch.setenv("PYTHONPATH", "/glider/src")
    monkeypatch.setenv("PYTHONSTARTUP", "/home/me/startup.py")
    monkeypatch.setenv("SOME_OTHER", "kept")

    env = child_env()

    assert "PYTHONPATH" not in env and "PYTHONSTARTUP" not in env
    assert env["SOME_OTHER"] == "kept"
    assert env["PYTHONIOENCODING"] == "utf-8"

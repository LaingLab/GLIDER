"""Windows miniscope I2C tunnel: byte-exact against Open Ephys' Bonsai driver.

Pins the command words GLIDER packs into Contrast/Gamma/Sharpness to the
reference implementation (open-ephys/bonsai-miniscope, Helpers.CreateCommand,
SendConfig and UclaMiniscopeV4.IssueStartCommands), so a refactor cannot
silently send other register values to an implanted animal's scope.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import cv2
import pytest

from glider.vision import camera_manager as cm


def _bonsai_command(address: int, *values: int) -> int:
    """Helpers.CreateCommand, transcribed."""
    packet = address
    if len(values) == 5:
        packet |= 0x01
        for i, v in enumerate(values):
            packet |= v << 8 * (1 + i)
    else:
        packet |= (len(values) + 1) << 8
        for i, v in enumerate(values):
            packet |= v << 8 * (2 + i)
    return packet


def _cap() -> MagicMock:
    cap = MagicMock(spec=cv2.VideoCapture)
    cap.set.return_value = True
    return cap


def _sent_words(cap: MagicMock) -> list[int]:
    calls = [c.args for c in cap.set.call_args_list]
    assert len(calls) % 3 == 0
    words = []
    for (p1, lo), (p2, mid), (p3, hi) in zip(calls[::3], calls[1::3], calls[2::3], strict=True):
        assert (p1, p2, p3) == (cv2.CAP_PROP_CONTRAST, cv2.CAP_PROP_GAMMA, cv2.CAP_PROP_SHARPNESS)
        words.append(lo | mid << 16 | hi << 32)
    return words


@pytest.mark.parametrize(
    "args",
    [(192, 31, 16), (192, 8, 32, 238, 160, 80), (254, 0), (238, 8, 127, 2), (32, 1, 0)],
)
def test_command_word_matches_bonsai(args):
    assert cm._create_miniscope_command(*args) == _bonsai_command(*args)


def test_start_sequence_matches_bonsai():
    cap = _cap()
    assert cm._init_miniscope_v4_serdes(cap) is True
    expected = [
        (192, 31, 16),
        (176, 5, 32),
        (192, 34, 2),
        (192, 32, 10),
        (192, 7, 176),
        (176, 15, 2),
        (176, 30, 10),
        (192, 8, 32, 238, 160, 80),
        (192, 16, 32, 238, 88, 80),
        (80, 65, 6, 7),
        (80, 61, 12),
        (254, 0),
        (238, 3, 3),
    ]
    assert _sent_words(cap) == [_bonsai_command(*e) for e in expected]


@pytest.mark.parametrize("percent, value", [(0, 255), (50, 127), (100, 0)])
def test_led_commands_match_bonsai(percent, value):
    cap = _cap()
    assert cm._set_miniscope_led_opencv(cap, percent) is True
    assert _sent_words(cap) == [_bonsai_command(32, 1, value), _bonsai_command(88, 0, 114, value)]


def test_ewl_command_matches_bonsai():
    cap = _cap()
    assert cm._set_miniscope_ewl_opencv(cap, 200) is True
    assert _sent_words(cap) == [_bonsai_command(238, 8, 200, 2)]


def test_failed_property_write_is_reported():
    cap = _cap()
    cap.set.side_effect = [True, False, True, True, True, True]
    assert cm._set_miniscope_led_opencv(cap, 10) is False

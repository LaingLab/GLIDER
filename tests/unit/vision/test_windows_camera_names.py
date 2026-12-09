"""Windows DirectShow camera names: parsed in device-index order (LL-99).

Regression: the parser only knew FFmpeg's pre-4.4 layout (a "DirectShow
video devices" header). Modern FFmpeg prints ``"Name" (video)`` lines with no
header, so it found nothing and fell back to WMI, whose list is not in
DirectShow order -- the wrong name went next to each index, and the FFmpeg
connect fallback opened a different camera by that name.
"""

from __future__ import annotations

import subprocess
from unittest.mock import patch

import pytest

from glider.vision import camera_manager as cm

# Captured from FFmpeg 8.1 on Windows 11 (GUIDs shortened).
MODERN = """\
[in#0 @ 000002403f3d7a00] "Meta Quest 3" (video)
[in#0 @ 000002403f3d7a00]   Alternative name "@device_sw_{860BB310}\\{0FEDCBA9}"
[in#0 @ 000002403f3d7a00] "Arena Cam" (video)
[in#0 @ 000002403f3d7a00]   Alternative name "@device_pnp_\\\\?\\usb#vid_1"
[in#0 @ 000002403f3d7a00] "OBS Virtual Camera" (none)
[in#0 @ 000002403f3d7a00]   Alternative name "@device_sw_{860BB310}\\{A3FCE0F5}"
[in#0 @ 000002403f3d7a00] "Microphone (Realtek(R) Audio)" (audio)
[in#0 @ 000002403f3d7a00]   Alternative name "@device_cm_{33D9A762}\\wave_{1}"
Error opening input file dummy.
"""

# FFmpeg 4.4-5.x prefix, a device exposing both media types.
DSHOW_PREFIX = """\
[dshow @ 0000020] "USB Camera" (audio, video)
[dshow @ 0000020]   Alternative name "@device_pnp_x"
[dshow @ 0000020] "Mic" (audio)
"""

LEGACY = """\
[dshow @ 0000020] DirectShow video devices (some may be both video and audio devices)
[dshow @ 0000020]  "Integrated Camera"
[dshow @ 0000020]     Alternative name "@device_pnp_\\\\?\\usb#vid_1"
[dshow @ 0000020]  "Miniscope"
[dshow @ 0000020]     Alternative name "@device_pnp_\\\\?\\usb#vid_2"
[dshow @ 0000020] DirectShow audio devices
[dshow @ 0000020]  "Microphone"
[dshow @ 0000020]     Alternative name "@device_cm_x"
"""


@pytest.mark.parametrize(
    "output, names",
    [
        (MODERN, ["Meta Quest 3", "Arena Cam", "OBS Virtual Camera"]),
        (DSHOW_PREFIX, ["USB Camera"]),
        (LEGACY, ["Integrated Camera", "Miniscope"]),
        ("", []),
    ],
)
def test_parse_dshow_video_names(output, names):
    assert cm._parse_dshow_video_names(output) == names


def _runner(ffmpeg_stderr: str, wmi_stdout: str):
    def run(cmd, **_kw):
        if "powershell" in cmd[0]:
            return subprocess.CompletedProcess(cmd, 0, stdout=wmi_stdout, stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=ffmpeg_stderr)

    return run


def test_modern_ffmpeg_names_win_over_wmi():
    # WMI lists the same cameras in another order (plus a scanner).
    wmi = "Arena Cam\nHP Scanner\nMeta Quest 3\n"
    with (
        patch.object(cm.sys, "platform", "win32"),
        patch.object(cm.subprocess, "run", side_effect=_runner(MODERN, wmi)),
    ):
        assert cm._get_windows_camera_names() == [
            "Meta Quest 3",
            "Arena Cam",
            "OBS Virtual Camera",
        ]


def test_wmi_still_labels_when_ffmpeg_lists_nothing():
    with (
        patch.object(cm.sys, "platform", "win32"),
        patch.object(cm.subprocess, "run", side_effect=_runner("", "Arena Cam\n")),
    ):
        assert cm._get_windows_camera_names() == ["Arena Cam"]
        # ...but never as names to open a device by.
        assert cm._get_dshow_camera_names() == []


def test_missing_ffmpeg_is_not_an_error():
    def run(cmd, **_kw):
        if "powershell" in cmd[0]:
            return subprocess.CompletedProcess(cmd, 0, stdout="Cam\n", stderr="")
        raise FileNotFoundError(cmd[0])

    with (
        patch.object(cm.sys, "platform", "win32"),
        patch.object(cm.subprocess, "run", side_effect=run),
    ):
        assert cm._get_dshow_camera_names() == []
        assert cm._get_windows_camera_names() == ["Cam"]


def test_ffmpeg_capture_selects_among_same_named_devices():
    """Two identical USB cameras: "video=<name>" alone always opens the first."""
    seen: list[list[str]] = []

    class _StopError(Exception):
        pass

    def popen(cmd, **_kw):
        seen.append(cmd)
        raise _StopError

    cap = cm.FFmpegCapture("USB Camera", 640, 480, 30, device_number=1)
    with (
        patch.object(cm, "find_executable", return_value="ffmpeg"),
        patch.object(cm.subprocess, "Popen", side_effect=popen),
    ):
        assert cap.open() is False
    cmd = seen[0]
    i = cmd.index("-video_device_number")
    assert cmd[i + 1] == "1"
    assert i < cmd.index("-i")  # an input option: must precede -i

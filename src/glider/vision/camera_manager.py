"""
Camera Manager - Enumerate and manage webcam devices.

Provides thread-safe webcam capture with configurable settings
and frame callbacks for video recording and CV processing.

Includes FFmpeg fallback for cameras that OpenCV cannot handle
(e.g., Y800/grayscale scientific cameras like ANYMAZE).
"""

import os
import re

# Suppress OpenCV warnings before importing cv2
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

import contextlib
import dataclasses
import io
import logging
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import Enum, auto
from queue import Empty, Queue
from typing import Any

import cv2
import numpy as np

from glider.core.executables import find_executable
from glider.vision import camera_backends

logger = logging.getLogger(__name__)

#: How many camera indices enumeration probes, and so the largest rig the UI
#: can see. Sixteen covers the behaviour arrays this is built for.
#:
#: Not free: each index opens a device, and on Windows an absent index can take
#: a noticeable moment to fail. That cost is why this is a fixed cap rather
#: than "scan until nothing answers" - indices are not necessarily contiguous,
#: so an early gap must not stop the scan.
MAX_CAMERAS = 16

#: How many consecutive empty indices end a scan. Four steps over the gap an
#: unplugged camera leaves without probing all sixteen slots on a machine that
#: has one webcam -- which cost about a second of startup and printed fifteen
#: OpenCV errors before this existed.
_STOP_AFTER_MISSES = 4


# Miniscope V4 hardware-safe value ranges. Validation lives at the public-API
# boundary (CameraManager.set_led_power / set_ewl_focus and
# CameraSettings.from_dict) so the operator's slider value, the saved-file
# value, and the actual hardware state cannot drift apart — prior code only
# clamped inside internal helpers, which silently broke reproducibility.
#
# LED is a power LED driven by a digital potentiometer; out-of-range values
# can push current past spec. EWL is an electrowetting lens (MAX14574
# driver); out-of-range values produce undefined voltages.
MINISCOPE_LED_MIN: int = 0
MINISCOPE_LED_MAX: int = 100
MINISCOPE_EWL_MIN: int = 0
MINISCOPE_EWL_MAX: int = 255


class FFmpegCapture:
    """
    FFmpeg-based video capture for cameras that OpenCV cannot handle.

    Uses FFmpeg's DirectShow input on Windows to capture frames from
    cameras with problematic formats like Y800 (grayscale).
    """

    def __init__(
        self,
        device_name: str,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        *,
        device_number: int = 0,
    ):
        """
        Initialize FFmpeg capture.

        Args:
            device_name: DirectShow device name (e.g., "ANY-MAZE 3.1")
            width: Frame width
            height: Frame height
            fps: Frames per second
            device_number: Which of several same-named devices (0 = first).
        """
        self._device_name = device_name
        self._device_number = device_number
        self._width = width
        self._height = height
        self._fps = fps
        self._process: subprocess.Popen | None = None
        self._frame_size = width * height * 3  # BGR output
        self._is_open = False

    def open(self) -> bool:
        """Start FFmpeg capture process."""
        if self._process is not None:
            self.release()

        # Check if ffmpeg is available
        ffmpeg_path = find_executable("ffmpeg")
        if not ffmpeg_path:
            logger.warning("FFmpeg not found in PATH")
            return False

        try:
            # FFmpeg command to capture from DirectShow and output raw BGR frames
            cmd = [
                ffmpeg_path,
                "-f",
                "dshow",
                "-video_size",
                f"{self._width}x{self._height}",
                "-framerate",
                str(self._fps),
                "-pixel_format",
                "gray",  # Request grayscale input (Y800)
                "-video_device_number",
                str(self._device_number),
                "-i",
                f"video={self._device_name}",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",  # Output as BGR for OpenCV
                "-an",  # No audio
                "-",  # Output to stdout
            ]

            logger.info(f"Starting FFmpeg capture: {' '.join(cmd)}")

            # Start FFmpeg process
            self._process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=self._frame_size * 4,  # Buffer a few frames
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            )

            # Give FFmpeg time to start
            time.sleep(1.0)

            # Check if process is still running
            if self._process.poll() is not None:
                stderr = self._process.stderr.read().decode() if self._process.stderr else ""
                logger.error(f"FFmpeg exited immediately: {stderr[:500]}")
                self._process = None
                return False

            # Close stderr now that startup check passed — leaving it open
            # can cause a deadlock if FFmpeg fills the pipe buffer.
            if self._process.stderr:
                try:
                    self._process.stderr.close()
                except Exception:
                    logger.debug("Could not close FFmpeg stderr pipe", exc_info=True)

            self._is_open = True
            logger.info("FFmpeg capture started successfully")
            return True

        except Exception as e:
            logger.error(f"Failed to start FFmpeg: {e}")
            self._process = None
            return False

    def isOpened(self) -> bool:
        """Check if capture is open."""
        return self._is_open and self._process is not None and self._process.poll() is None

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Read a frame from FFmpeg."""
        if not self.isOpened():
            return False, None

        try:
            # Read raw frame data
            raw_frame = self._process.stdout.read(self._frame_size)

            if len(raw_frame) != self._frame_size:
                return False, None

            # Convert to numpy array
            frame = np.frombuffer(raw_frame, dtype=np.uint8)
            frame = frame.reshape((self._height, self._width, 3))

            return True, frame

        except Exception as e:
            logger.debug(f"FFmpeg read error: {e}")
            return False, None

    def grab(self) -> bool:
        """Grab a frame (for compatibility with OpenCV API)."""
        ret, self._last_frame = self.read()
        return ret

    def retrieve(self) -> tuple[bool, np.ndarray | None]:
        """Retrieve the last grabbed frame."""
        if hasattr(self, "_last_frame") and self._last_frame is not None:
            return True, self._last_frame
        return False, None

    def get(self, prop_id: int) -> float:
        """Get property (limited support for compatibility)."""
        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self._width)
        elif prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self._height)
        elif prop_id == cv2.CAP_PROP_FPS:
            return float(self._fps)
        elif prop_id == cv2.CAP_PROP_FOURCC:
            return float(cv2.VideoWriter_fourcc(*"BGR3"))
        return 0.0

    def set(self, prop_id: int, value: float) -> bool:
        """Set property (limited support - requires restart)."""
        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            self._width = int(value)
            return True
        elif prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            self._height = int(value)
            return True
        elif prop_id == cv2.CAP_PROP_FPS:
            self._fps = int(value)
            return True
        return False

    def release(self) -> None:
        """Release FFmpeg process."""
        self._is_open = False
        if self._process is not None:
            try:
                self._process.terminate()
                self._process.wait(timeout=2)
            except Exception:
                try:
                    self._process.kill()
                except Exception:
                    logger.debug("Could not kill FFmpeg process", exc_info=True)
            self._process = None
            logger.info("FFmpeg capture released")


def _get_camera_backend() -> int:
    """Get the appropriate camera backend for the current platform."""
    if sys.platform == "win32":
        return cv2.CAP_DSHOW
    elif sys.platform == "linux":
        return cv2.CAP_V4L2
    else:
        # macOS and others - let OpenCV auto-select
        return cv2.CAP_ANY


def _get_windows_fallback_backends() -> list[int]:
    """Get list of backends to try on Windows in order of preference."""
    return [
        cv2.CAP_DSHOW,  # DirectShow - most compatible with USB cameras
        cv2.CAP_FFMPEG,  # FFmpeg - better format support including Y800
        cv2.CAP_ANY,  # Auto-detect - fallback
    ]


# Common pixel formats to try for problematic cameras
# Y800/GREY first for scientific cameras like ANYMAZE
PIXEL_FORMATS_TO_TRY = [
    "Y800",  # 8-bit grayscale - ANYMAZE and scientific cameras
    "GREY",  # 8-bit grayscale (alternate name)
    "Y8  ",  # 8-bit grayscale (with padding)
    None,  # Let camera choose default
    "MJPG",  # Motion JPEG - widely supported
    "YUY2",  # YUV 4:2:2 - common USB camera format
    "YUYV",  # Same as YUY2, different name
    "NV12",  # YUV 4:2:0 - used by some cameras
    "I420",  # YUV 4:2:0 planar
    "RAW ",  # Raw format
]


def _is_raspberry_pi() -> bool:
    """Check if running on a Raspberry Pi."""
    try:
        with open("/proc/device-tree/model") as f:
            model = f.read().lower()
            return "raspberry pi" in model
    except (FileNotFoundError, PermissionError):
        return False


_DSHOW_DEVICE_LINE = re.compile(r'^\[[^\]]*\]\s+"(?P<name>[^"]*)"(?:\s+\((?P<types>[^)]*)\))?\s*$')


def _parse_dshow_video_names(output: str) -> list[str]:
    """DirectShow video device names, in index order, from ``ffmpeg -list_devices``.

    Two layouts exist. Old FFmpeg prints a "DirectShow video devices" header
    and bare quoted names. FFmpeg 4.4+ drops the headers and tags each device
    with its media types -- ``"Cam" (video)``, ``"Mic" (audio)``, and
    ``"Virtual Cam" (none)`` for a video-category device that reports none --
    and from 6.x the line prefix is ``[in#0 @ ...]`` rather than
    ``[dshow @ ...]``. Video-category devices come first in both, in the order
    OpenCV's DirectShow backend numbers them. "Alternative name" lines never
    match: their quote does not follow the prefix.
    """
    names: list[str] = []
    in_video_section = False
    for line in output.splitlines():
        if "DirectShow video devices" in line:
            in_video_section = True
            continue
        if "DirectShow audio devices" in line:
            in_video_section = False
            continue
        m = _DSHOW_DEVICE_LINE.match(line.strip())
        if not m:
            continue
        types = m.group("types")
        if types is None:
            if in_video_section:
                names.append(m.group("name"))
        elif "video" in types or types.strip() == "none":
            names.append(m.group("name"))
    return names


def _get_dshow_camera_names() -> list[str]:
    """DirectShow video device names from FFmpeg, in device-index order.

    Empty when FFmpeg is missing or lists nothing. Only these names are safe
    to pair with a DirectShow index or to open a device by name.
    """
    if sys.platform != "win32":
        return []
    ffmpeg = find_executable("ffmpeg") or "ffmpeg"
    try:
        result = subprocess.run(
            [ffmpeg, "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
            capture_output=True,
            text=True,
            timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError) as e:
        logger.debug(f"FFmpeg DirectShow listing failed: {e}")
        return []
    return _parse_dshow_video_names(result.stderr or "")  # ffmpeg writes to stderr


def _get_windows_camera_names() -> list[str]:
    """
    Get camera device names on Windows using DirectShow enumeration.

    Falls back to WMI when FFmpeg is unavailable. The WMI list is neither in
    DirectShow order nor limited to DirectShow devices, so it serves as labels
    only; never open a device by a name from here (use
    :func:`_get_dshow_camera_names`).

    Returns:
        List of camera device names in order (index 0, 1, 2, ...)
    """
    if sys.platform != "win32":
        return []

    camera_names = _get_dshow_camera_names()
    try:
        # Fallback: Use PowerShell WMI query
        if not camera_names:
            ps_command = """
            Get-CimInstance Win32_PnPEntity |
            Where-Object { $_.PNPClass -eq 'Camera' -or $_.PNPClass -eq 'Image' } |
            Select-Object -ExpandProperty Name
            """

            result = subprocess.run(
                ["powershell", "-Command", ps_command],
                capture_output=True,
                text=True,
                timeout=5,
                creationflags=(
                    subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
                ),
            )

            if result.returncode == 0 and result.stdout.strip():
                camera_names = [n.strip() for n in result.stdout.strip().split("\n") if n.strip()]

    except Exception as e:
        logger.debug(f"Failed to get camera names: {e}")

    return camera_names


def _wake_up_miniscope(device_index: int) -> bool:
    """
    Wake up miniscope hardware using v4l2-ctl commands.

    Miniscopes require specific initialization to turn on the LED
    and configure the sensor properly.

    Args:
        device_index: Camera device index (e.g., 2 for /dev/video2)

    Returns:
        True if wake-up commands succeeded
    """
    import subprocess

    device_path = f"/dev/video{device_index}"

    try:
        # Set exposure time
        subprocess.run(
            ["v4l2-ctl", "-d", device_path, "--set-ctrl=exposure_time_absolute=100"],
            capture_output=True,
            timeout=2,
        )
        # Reset saturation to kick the LED
        subprocess.run(
            ["v4l2-ctl", "-d", device_path, "--set-ctrl=saturation=0"],
            capture_output=True,
            timeout=2,
        )
        time.sleep(0.1)
        subprocess.run(
            ["v4l2-ctl", "-d", device_path, "--set-ctrl=saturation=128"],
            capture_output=True,
            timeout=2,
        )
        # Set brightness
        subprocess.run(
            ["v4l2-ctl", "-d", device_path, "--set-ctrl=brightness=50"],
            capture_output=True,
            timeout=2,
        )
        logger.info(f"Miniscope wake-up sequence completed for {device_path}")
        return True
    except FileNotFoundError:
        logger.warning("v4l2-ctl not found - miniscope wake-up skipped")
        return False
    except subprocess.TimeoutExpired:
        logger.warning("Miniscope wake-up timed out")
        return False
    except Exception as e:
        logger.warning(f"Miniscope wake-up failed: {e}")
        return False


def _apply_miniscope_controls(device_index: int, settings: "CameraSettings") -> bool:
    """
    Apply all miniscope camera controls via v4l2-ctl.

    Args:
        device_index: Camera device index (e.g., 2 for /dev/video2)
        settings: Camera settings containing control values

    Returns:
        True if controls were applied successfully
    """
    import subprocess

    device_path = f"/dev/video{device_index}"

    # Map settings to v4l2-ctl control names
    controls = {
        "brightness": settings.brightness,
        "contrast": settings.contrast,
        "saturation": settings.saturation,
        "hue": settings.hue,
        "gamma": settings.gamma,
        "gain": settings.gain,
        "sharpness": settings.sharpness,
        "exposure_time_absolute": settings.exposure_time,
        "focus_absolute": settings.focus,
        "zoom_absolute": settings.zoom,
        "iris_absolute": settings.iris,
    }

    try:
        for ctrl_name, ctrl_value in controls.items():
            result = subprocess.run(
                ["v4l2-ctl", "-d", device_path, f"--set-ctrl={ctrl_name}={ctrl_value}"],
                capture_output=True,
                timeout=2,
                text=True,
            )
            if result.returncode != 0 and result.stderr:
                # Some controls may not be supported - log but don't fail
                logger.debug(f"Control {ctrl_name} not applied: {result.stderr.strip()}")

        logger.info(f"Applied miniscope controls to {device_path}")
        return True
    except FileNotFoundError:
        logger.warning("v4l2-ctl not found - miniscope controls not applied")
        return False
    except subprocess.TimeoutExpired:
        logger.warning("Miniscope control application timed out")
        return False
    except Exception as e:
        logger.warning(f"Failed to apply miniscope controls: {e}")
        return False


def _send_miniscope_i2c_command(
    device_index: int, contrast: int, gamma: int, sharpness: int
) -> bool:
    """
    Send an I2C command to Miniscope V4 via UVC control tunnel.

    The Miniscope DAQ uses Contrast/Gamma/Sharpness UVC controls as a tunnel
    to send arbitrary I2C commands to the hardware. The byte layout is:
    - Sharpness: data2 | data1
    - Gamma: data0 | reg0
    - Contrast: packet_length | i2c_address

    Note: Contrast and Gamma values must be divided by 100 due to UVC scaling.

    Args:
        device_index: Camera device index
        contrast: Contrast value (packet_length << 8 | i2c_address)
        gamma: Gamma value (data0 << 8 | reg0)
        sharpness: Sharpness value (data2 << 8 | data1)

    Returns:
        True if command was sent successfully
    """
    import subprocess

    device_path = f"/dev/video{device_index}"

    # UVC controls are scaled by 100 for contrast and gamma
    contrast_scaled = contrast / 100.0
    gamma_scaled = gamma / 100.0

    try:
        # Set sharpness first (no scaling needed)
        subprocess.run(
            ["v4l2-ctl", "-d", device_path, f"--set-ctrl=sharpness={sharpness}"],
            capture_output=True,
            timeout=2,
        )
        # Set gamma (scaled)
        subprocess.run(
            ["v4l2-ctl", "-d", device_path, f"--set-ctrl=gamma={gamma_scaled}"],
            capture_output=True,
            timeout=2,
        )
        # Set contrast last (triggers the I2C transaction)
        subprocess.run(
            ["v4l2-ctl", "-d", device_path, f"--set-ctrl=contrast={contrast_scaled}"],
            capture_output=True,
            timeout=2,
        )
        return True
    except Exception as e:
        logger.debug(f"I2C command failed: {e}")
        return False


def _set_miniscope_led(device_index: int, power_percent: int) -> bool:
    """
    Set Miniscope V4 LED power.

    LED control requires two I2C commands:
    1. MCU (address 0x20): Enable/disable LED driver
    2. Digital potentiometer (address 0x58): Set brightness

    Args:
        device_index: Camera device index
        power_percent: LED power 0-100 (0=off, 100=max brightness)

    Returns:
        True if LED was set successfully
    """
    # Convert percentage to hardware value (0-255, where 255=off, 0=brightest)
    # Clamp to valid range
    power_percent = max(0, min(100, power_percent))

    if power_percent == 0:
        # Turn off LED
        led_value = 255
    else:
        # Map 1-100% to 254-0 (inverted, brighter = lower value)
        led_value = int(255 - (power_percent * 255 / 100))
        led_value = max(0, min(254, led_value))

    logger.debug(f"Setting LED power: {power_percent}% -> hardware value {led_value}")

    # Command 1: MCU (address 0x20)
    # Sets LED enable state - register 0x01
    # Format: contrast=0x0320, gamma=(led_value<<8)|0x01, sharpness=0x0000
    contrast1 = 0x0320  # length=3, address=0x20
    gamma1 = (led_value << 8) | 0x01  # led_value, register 0x01
    sharpness1 = 0x0000

    success1 = _send_miniscope_i2c_command(device_index, contrast1, gamma1, sharpness1)

    # Small delay between commands
    time.sleep(0.05)

    # Command 2: Digital potentiometer (address 0x58)
    # Sets brightness via voltage divider
    # Format: contrast=0x0458, gamma=0x7200, sharpness=led_value
    # The 0x72 (114) is a hardcoded value for the voltage divider reference
    contrast2 = 0x0458  # length=4, address=0x58
    gamma2 = 0x7200  # hardcoded 0x72, register 0x00
    sharpness2 = led_value

    success2 = _send_miniscope_i2c_command(device_index, contrast2, gamma2, sharpness2)

    if success1 and success2:
        logger.info(f"Miniscope LED set to {power_percent}%")
    else:
        logger.warning(f"Failed to set Miniscope LED (cmd1={success1}, cmd2={success2})")

    return success1 and success2


def _set_miniscope_ewl_focus(device_index: int, focus_value: int) -> bool:
    """
    Set Miniscope V4 electrowetting lens (EWL) focus.

    Args:
        device_index: Camera device index
        focus_value: Focus position 0-255

    Returns:
        True if focus was set successfully
    """
    # Clamp to valid range
    focus_value = max(0, min(255, focus_value))

    logger.debug(f"Setting EWL focus to {focus_value}")

    # EWL focus command
    # Address 0xEE, register 0x08
    # Format: contrast=0x04EE, gamma=(focus_value<<8)|0x08, sharpness=0x0002
    contrast = 0x04EE  # length=4, address=0xEE
    gamma = (focus_value << 8) | 0x08  # focus value, register 0x08
    sharpness = 0x0002  # data for EWL

    success = _send_miniscope_i2c_command(device_index, contrast, gamma, sharpness)

    if success:
        logger.info(f"Miniscope EWL focus set to {focus_value}")
    else:
        logger.warning("Failed to set Miniscope EWL focus")

    return success


def _apply_miniscope_hardware_controls(device_index: int, settings: "CameraSettings") -> bool:
    """
    Apply Miniscope V4 hardware controls (LED and EWL).

    Args:
        device_index: Camera device index
        settings: Camera settings with led_power and ewl_focus

    Returns:
        True if controls were applied successfully
    """
    success = True

    # Set LED power
    if not _set_miniscope_led(device_index, settings.led_power):
        success = False

    # Small delay between commands
    time.sleep(0.1)

    # Set EWL focus
    if not _set_miniscope_ewl_focus(device_index, settings.ewl_focus):
        success = False

    return success


# =============================================================================
# Windows Miniscope Control via OpenCV
# =============================================================================
# On Windows, miniscope I2C commands are sent by encoding them into
# Contrast/Gamma/Sharpness camera properties. This matches the Bonsai.Miniscope
# implementation and works with the Cypress FX3 USB controller.
# =============================================================================


def _create_miniscope_command(i2c_addr: int, *data_bytes: int) -> int:
    """
    Create a 64-bit command for miniscope firmware.

    Format matches Bonsai.Miniscope Helpers.CreateCommand() exactly.

    Args:
        i2c_addr: I2C device address (e.g., 32 for MCU, 88 for pot, 238 for EWL)
        data_bytes: Up to 5 data bytes to send

    Returns:
        64-bit command word
    """
    command = i2c_addr

    if len(data_bytes) == 5:
        # Full 6-byte package: set address LSB to 1
        command |= 0x01
        for i, byte in enumerate(data_bytes):
            command |= (byte & 0xFF) << (8 * (i + 1))
    else:
        # Partial package: encode (length + 1) in second byte
        command |= (len(data_bytes) + 1) << 8
        for i, byte in enumerate(data_bytes):
            command |= (byte & 0xFF) << (8 * (i + 2))

    return command


def _send_miniscope_config_opencv(cap: cv2.VideoCapture, command: int) -> bool:
    """
    Send command to miniscope by splitting across Contrast/Gamma/Sharpness.

    This matches the Bonsai.Miniscope SendConfig implementation exactly.

    Args:
        cap: OpenCV VideoCapture object
        command: 64-bit command word

    Returns:
        True if all properties were set successfully
    """
    # Split 64-bit command into three 16-bit values
    # Bonsai order: Contrast (bits 0-15), Gamma (bits 16-31), Sharpness (bits 32-47)
    contrast_val = command & 0xFFFF
    gamma_val = (command >> 16) & 0xFFFF
    sharpness_val = (command >> 32) & 0xFFFF

    # Send via camera properties in correct order (Contrast, Gamma, Sharpness)
    r1 = cap.set(cv2.CAP_PROP_CONTRAST, contrast_val)
    r2 = cap.set(cv2.CAP_PROP_GAMMA, gamma_val)
    r3 = cap.set(cv2.CAP_PROP_SHARPNESS, sharpness_val)

    return r1 and r2 and r3


def _init_miniscope_v4_serdes(cap: cv2.VideoCapture) -> bool:
    """
    Initialize Miniscope V4 SERDES link, IMU, and DAQ.

    This replicates Bonsai.Miniscope's IssueStartCommands() sequence exactly.
    Must be called before LED/EWL commands will work, because these commands
    configure the I2C pass-through on the deserializer/serializer so that
    downstream I2C devices (MCU, potentiometer, EWL driver) are reachable.

    I2C Address Map:
        192 (0xC0) = MAX9271 Deserializer (on DAQ board)
        176 (0xB0) = MAX9272 Serializer (on Miniscope head)
         80 (0x50) = BNO055 IMU (on Miniscope head)
        254 (0xFE) = DAQ internal config (not a real I2C device)
        238 (0xEE) = MAX14574 EWL Driver (electrowetting lens)

    Args:
        cap: OpenCV VideoCapture object (must be opened)

    Returns:
        True if all commands were sent successfully
    """
    sc = _send_miniscope_config_opencv
    cc = _create_miniscope_command
    all_ok = True

    # 1. SERDES configuration (deserializer + serializer)
    all_ok &= sc(cap, cc(192, 31, 16))  # DES 0xC0: reg 0x1F = 0x10
    all_ok &= sc(cap, cc(176, 5, 32))  # SER 0xB0: reg 0x05 = 0x20
    all_ok &= sc(cap, cc(192, 34, 2))  # DES: reg 0x22 = 0x02
    all_ok &= sc(cap, cc(192, 32, 10))  # DES: reg 0x20 = 0x0A
    all_ok &= sc(cap, cc(192, 7, 176))  # DES: reg 0x07 = 0xB0
    all_ok &= sc(cap, cc(176, 15, 2))  # SER: reg 0x0F = 0x02
    all_ok &= sc(cap, cc(176, 30, 10))  # SER: reg 0x1E = 0x0A

    # 2. DES I2C address translation tables (pass-through to downstream devices)
    all_ok &= sc(cap, cc(192, 8, 32, 238, 160, 80))
    all_ok &= sc(cap, cc(192, 16, 32, 238, 88, 80))

    # 3. BNO055 IMU configuration (address 80 = 0x50)
    all_ok &= sc(cap, cc(80, 65, 6, 7))  # Axis remap + sign
    all_ok &= sc(cap, cc(80, 61, 12))  # Operation mode = NDOF

    # 4. DAQ config + EWL driver init
    all_ok &= sc(cap, cc(254, 0))  # DAQ: enable BNO
    all_ok &= sc(cap, cc(238, 3, 3))  # EWL MAX14574: enable

    if all_ok:
        logger.info("Miniscope V4 SERDES/DAQ initialization complete")
    else:
        logger.warning("Some Miniscope V4 init commands failed (may still work)")

    return all_ok


def _set_miniscope_led_opencv(cap: cv2.VideoCapture, power_percent: int) -> bool:
    """
    Set Miniscope V4 LED power using OpenCV (Windows).

    Args:
        cap: OpenCV VideoCapture object
        power_percent: LED power 0-100 (0=off, 100=max brightness)

    Returns:
        True if LED was set successfully
    """
    power_percent = max(0, min(100, power_percent))

    # Convert to 0-255 and invert (miniscope uses inverted scale)
    led_value = int(255 - (power_percent * 2.55))

    logger.debug(f"Setting LED power: {power_percent}% -> hardware value {led_value}")

    # Command 1: MCU (I2C address 32 = 0x20)
    cmd1 = _create_miniscope_command(32, 1, led_value)
    success1 = _send_miniscope_config_opencv(cap, cmd1)

    # Command 2: Digital potentiometer (I2C address 88 = 0x58)
    cmd2 = _create_miniscope_command(88, 0, 114, led_value)
    success2 = _send_miniscope_config_opencv(cap, cmd2)

    if success1 and success2:
        logger.info(f"Miniscope LED set to {power_percent}%")
    else:
        logger.warning(f"Failed to set Miniscope LED (cmd1={success1}, cmd2={success2})")

    return success1 and success2


def _init_miniscope_ewl_opencv(cap: cv2.VideoCapture) -> bool:
    """
    Initialize the EWL (Electrowetting Lens) driver.

    Must be called before set_ewl_focus().

    Args:
        cap: OpenCV VideoCapture object

    Returns:
        True if initialization was successful
    """
    # Initialize MAX14574 EWL driver (I2C address 238 = 0xEE)
    cmd = _create_miniscope_command(238, 3, 3)
    success = _send_miniscope_config_opencv(cap, cmd)

    if success:
        logger.debug("EWL driver initialized")
    else:
        logger.warning("Failed to initialize EWL driver")

    return success


def _set_miniscope_ewl_opencv(cap: cv2.VideoCapture, focus_value: int) -> bool:
    """
    Set Miniscope V4 EWL focus using OpenCV (Windows).

    Args:
        cap: OpenCV VideoCapture object
        focus_value: Focus position 0-255 (128 is neutral)

    Returns:
        True if focus was set successfully
    """
    focus_value = max(0, min(255, focus_value))

    logger.debug(f"Setting EWL focus to {focus_value}")

    # EWL focus command: address 238 (0xEE), register 8, value, mode 2
    cmd = _create_miniscope_command(238, 8, focus_value, 2)
    success = _send_miniscope_config_opencv(cap, cmd)

    if success:
        logger.info(f"Miniscope EWL focus set to {focus_value}")
    else:
        logger.warning("Failed to set Miniscope EWL focus")

    return success


# Picamera2 is imported lazily to avoid crashes from numpy version conflicts
_picamera2_available = None  # None = not checked yet, True/False = checked
_Picamera2 = None  # Will hold the class if available


@dataclass
class CameraInfo:
    """Information about an available camera."""

    index: int
    name: str
    resolutions: list[tuple[int, int]] = field(default_factory=list)
    max_fps: float = 30.0
    is_available: bool = True

    def __str__(self) -> str:
        return f"{self.name} (Index {self.index})"


@dataclass
class CameraSettings:
    """Camera configuration settings."""

    camera_index: int = 0
    resolution: tuple[int, int] = (640, 480)
    fps: int = 30
    exposure: int = -1  # -1 = auto
    brightness: int = 128
    contrast: int = 128
    saturation: int = 128
    auto_focus: bool = True
    auto_exposure: bool = True
    connection_timeout: float = 5.0  # Seconds to wait for camera connection
    force_backend: str | None = None  # "v4l2", "picamera2", or None for auto
    pixel_format: str | None = None  # "YUYV", "MJPG", or None for auto
    miniscope_mode: bool = False  # Enable miniscope-specific initialization
    buffer_size: int = 1  # Frame buffer size (1 = lowest latency)
    # Miniscope-specific controls (v4l2-ctl)
    hue: int = 0  # -32768 to 32767
    gamma: int = 0  # 0 to 65535
    gain: int = 0  # 0 to 65535
    sharpness: int = 0  # 0 to 65535
    exposure_time: int = 100  # Exposure time absolute
    focus: int = 0  # 0 to 65535
    zoom: int = 0  # 0 to 65535
    iris: int = 0  # 0 to 65535
    # Miniscope V4 hardware controls (sent via UVC I2C tunnel)
    led_power: int = 0  # 0-100 (percentage, 0=off, 100=max brightness)
    ewl_focus: int = 128  # 0-255 (electrowetting lens focus)
    # Audio recording
    audio_device_name: str | None = None  # Selected mic name
    audio_device_index: int | None = None  # Device index (runtime cache)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "camera_index": self.camera_index,
            "resolution": list(self.resolution),
            "fps": self.fps,
            "exposure": self.exposure,
            "brightness": self.brightness,
            "contrast": self.contrast,
            "saturation": self.saturation,
            "auto_focus": self.auto_focus,
            "auto_exposure": self.auto_exposure,
            "connection_timeout": self.connection_timeout,
            "force_backend": self.force_backend,
            "pixel_format": self.pixel_format,
            "miniscope_mode": self.miniscope_mode,
            "buffer_size": self.buffer_size,
            "hue": self.hue,
            "gamma": self.gamma,
            "gain": self.gain,
            "sharpness": self.sharpness,
            "exposure_time": self.exposure_time,
            "focus": self.focus,
            "zoom": self.zoom,
            "iris": self.iris,
            "led_power": self.led_power,
            "ewl_focus": self.ewl_focus,
            "audio_device_name": self.audio_device_name,
            "audio_device_index": self.audio_device_index,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CameraSettings":
        """Deserialize from dictionary.

        Miniscope safety-critical fields (``led_power``, ``ewl_focus``) are
        clamped to their hardware-safe range with a warning if the loaded
        value was out of range. Protects against a hand-edited or malformed
        ``.glider`` file driving the LED or EWL outside spec on load.
        """
        led_raw = data.get("led_power", 0)
        try:
            led = int(led_raw)
        except (TypeError, ValueError):
            logger.warning("led_power %r in saved file is not an int; defaulting to 0", led_raw)
            led = 0
        if not (MINISCOPE_LED_MIN <= led <= MINISCOPE_LED_MAX):
            logger.warning(
                "led_power %s in saved file is outside [%s, %s]; clamping",
                led,
                MINISCOPE_LED_MIN,
                MINISCOPE_LED_MAX,
            )
            led = max(MINISCOPE_LED_MIN, min(MINISCOPE_LED_MAX, led))

        ewl_raw = data.get("ewl_focus", 128)
        try:
            ewl = int(ewl_raw)
        except (TypeError, ValueError):
            logger.warning("ewl_focus %r in saved file is not an int; defaulting to 128", ewl_raw)
            ewl = 128
        if not (MINISCOPE_EWL_MIN <= ewl <= MINISCOPE_EWL_MAX):
            logger.warning(
                "ewl_focus %s in saved file is outside [%s, %s]; clamping",
                ewl,
                MINISCOPE_EWL_MIN,
                MINISCOPE_EWL_MAX,
            )
            ewl = max(MINISCOPE_EWL_MIN, min(MINISCOPE_EWL_MAX, ewl))

        return cls(
            camera_index=data.get("camera_index", 0),
            resolution=tuple(data.get("resolution", [640, 480])),
            fps=data.get("fps", 30),
            exposure=data.get("exposure", -1),
            brightness=data.get("brightness", 128),
            contrast=data.get("contrast", 128),
            saturation=data.get("saturation", 128),
            auto_focus=data.get("auto_focus", True),
            auto_exposure=data.get("auto_exposure", True),
            connection_timeout=data.get("connection_timeout", 5.0),
            force_backend=data.get("force_backend", None),
            pixel_format=data.get("pixel_format", None),
            miniscope_mode=data.get("miniscope_mode", False),
            buffer_size=data.get("buffer_size", 1),
            hue=data.get("hue", 0),
            gamma=data.get("gamma", 0),
            gain=data.get("gain", 0),
            sharpness=data.get("sharpness", 0),
            exposure_time=data.get("exposure_time", 100),
            focus=data.get("focus", 0),
            zoom=data.get("zoom", 0),
            iris=data.get("iris", 0),
            led_power=led,
            ewl_focus=ewl,
            audio_device_name=data.get("audio_device_name"),
            audio_device_index=data.get("audio_device_index"),
        )


class CameraState(Enum):
    """State of the camera connection."""

    DISCONNECTED = auto()
    CONNECTING = auto()
    CONNECTED = auto()
    STREAMING = auto()
    ERROR = auto()


#: Settings that change the stream itself. Applied by reconnecting, and never
#: while a recording is taking the frames (see ``CameraManager.apply_settings``).
STREAM_FIELDS = frozenset(
    {
        "camera_index",
        "resolution",
        "fps",
        "force_backend",
        "pixel_format",
        "miniscope_mode",
        "buffer_size",
    }
)

#: Miniscope controls a Linux connect sends through v4l2-ctl.
_MINISCOPE_V4L2_FIELDS = frozenset(
    {
        "brightness",
        "contrast",
        "saturation",
        "hue",
        "gamma",
        "gain",
        "sharpness",
        "exposure_time",
        "focus",
        "zoom",
        "iris",
        "led_power",
        "ewl_focus",
    }
)


def _auto_exposure_values(capture) -> tuple[float, float]:
    """``(auto, manual)`` values of CAP_PROP_AUTO_EXPOSURE for this capture's backend.

    OpenCV passes the value through to the driver. V4L2's menu is
    1 = manual, 3 = aperture-priority auto, so the 1 written for "auto"
    everywhere selected manual exposure there.
    """
    try:
        backend = str(capture.getBackendName()).upper()
    except Exception:
        backend = ""
    if backend == "V4L2":
        return 3.0, 1.0
    return 1.0, 0.0


class CameraManager:
    """
    Manages camera devices for video capture.

    Features:
    - Enumerate available webcams
    - Thread-safe frame capture
    - Configurable camera settings
    - Frame callbacks for processing pipelines
    """

    # Common resolutions to test
    COMMON_RESOLUTIONS = [
        (640, 480),
        (720, 540),
        (800, 600),
        (1280, 720),
        (1920, 1080),
    ]

    def __init__(self):
        """Initialize the camera manager."""
        self._capture: cv2.VideoCapture | None = None
        self._picamera2 = None  # Picamera2 instance for Pi cameras
        self._using_picamera2 = False
        self._using_ffmpeg = False  # FFmpeg fallback for Y800 cameras
        # Plugin cameras run on their own frame clock; the software throttle
        # only drops frames against it.
        self._hardware_paced = False
        self._settings = CameraSettings()
        self._state = CameraState.DISCONNECTED
        self._capture_thread: threading.Thread | None = None
        self._frame_queue: Queue = Queue(maxsize=2)  # Double buffer
        self._running = False
        self._frame_callbacks: list[Callable[[np.ndarray, float], None]] = []
        self._error_callbacks: list[Callable[[str], None]] = []
        self._lock = threading.Lock()
        self._last_frame: np.ndarray | None = None
        self._last_timestamp: float = 0.0
        self._fps_counter = 0
        self._fps_timer = time.time()
        self._current_fps = 0.0
        self._target_frame_interval = 1.0 / max(self._settings.fps, 1)
        self._last_miniscope_kick = float("-inf")
        self._miniscope_kicker: threading.Thread | None = None
        #: Handles a stuck capture loop is still reading; it releases them on exit.
        self._orphaned_handles: list = []

    @property
    def state(self) -> CameraState:
        """Current camera state."""
        return self._state

    @property
    def is_connected(self) -> bool:
        """Whether a camera is connected."""
        return self._state in (CameraState.CONNECTED, CameraState.STREAMING)

    @property
    def is_streaming(self) -> bool:
        """Whether camera is actively streaming."""
        return self._state == CameraState.STREAMING

    @property
    def settings(self) -> CameraSettings:
        """Current camera settings."""
        return self._settings

    @property
    def current_fps(self) -> float:
        """Current frames per second."""
        return self._current_fps

    @staticmethod
    def enumerate_cameras(
        max_cameras: int = MAX_CAMERAS,
        stop_after_misses: int | None = _STOP_AFTER_MISSES,
        skip_indices: Iterable[int] = (),
    ) -> list[CameraInfo]:
        """
        Enumerate all available camera devices.

        This does a quick scan - just checks if cameras can be opened,
        without trying to read frames. Format negotiation happens during connect.

        Args:
            max_cameras: Highest camera index to consider.
            stop_after_misses: Give up after this many consecutive empty
                indices. ``None`` probes every index up to *max_cameras*.
            skip_indices: Indices already open elsewhere in this process. They
                are not probed or returned, but count as present: a camera
                that is streaming can refuse a second open, and read as a
                miss that would end the scan before the cameras past it.

        Returns:
            List of available cameras
        """
        cameras = []
        found_indices = set()  # Track which indices we've already found
        skip = set(skip_indices)

        # Also suppress OpenCV's internal logging
        old_log_level = os.environ.get("OPENCV_LOG_LEVEL", "")
        os.environ["OPENCV_LOG_LEVEL"] = "SILENT"

        try:
            # Suppress OpenCV warnings written to stderr without replacing
            # sys.stderr globally (which is not thread-safe).
            with contextlib.redirect_stderr(io.StringIO()):
                # Get camera names on Windows
                camera_names = _get_windows_camera_names() if sys.platform == "win32" else []

                # On Windows, use DirectShow only for enumeration
                # CAP_ANY triggers multiple backends (MSMF, obsensor, etc.) that can
                # leave cameras in a bad state and cause extremely slow enumeration
                if sys.platform == "win32":
                    backends_to_try = [cv2.CAP_DSHOW]
                else:
                    backends_to_try = [_get_camera_backend()]

                for backend in backends_to_try:
                    misses = 0
                    for i in range(max_cameras):
                        # Probing an absent index is not free -- on macOS each
                        # one costs tens of milliseconds and prints an OpenCV
                        # error -- so stop once a run of them says we are past
                        # the end. The run has to be long enough to step over a
                        # gap left by an unplugged camera, which is why this is
                        # not "stop at the first miss".
                        if stop_after_misses is not None and misses >= stop_after_misses:
                            break

                        if i in skip:
                            misses = 0
                            continue

                        # Skip if we already found this camera index
                        if i in found_indices:
                            continue

                        try:
                            # Quick check - just see if camera opens
                            # Don't try to read frames here (too slow for problematic cameras)
                            cap = cv2.VideoCapture(i, backend)
                            if not cap.isOpened():
                                misses += 1
                            else:
                                misses = 0
                            if cap.isOpened():
                                # Camera found - add it to the list
                                # Use detected name if available, otherwise fallback
                                if i < len(camera_names) and camera_names[i]:
                                    name = camera_names[i]
                                else:
                                    name = f"Camera {i}"

                                # Get basic info without reading frames
                                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
                                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
                                max_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

                                cameras.append(
                                    CameraInfo(
                                        index=i,
                                        name=name,
                                        resolutions=[(w, h)] + CameraManager.COMMON_RESOLUTIONS,
                                        max_fps=max_fps,
                                        is_available=True,
                                    )
                                )
                                found_indices.add(i)
                                cap.release()
                                continue  # Found; advance to the next index

                            cap.release()
                        except Exception as e:
                            # Some cameras/backends can throw exceptions during enumeration
                            logger.debug(
                                f"Error enumerating camera {i} with backend {backend}: {e}"
                            )
        finally:
            # Restore OpenCV log level
            if old_log_level:
                os.environ["OPENCV_LOG_LEVEL"] = old_log_level
            elif "OPENCV_LOG_LEVEL" in os.environ:
                del os.environ["OPENCV_LOG_LEVEL"]

        # Cameras from plugin backends (machine-vision SDKs OpenCV cannot see).
        try:
            for index, cam in camera_backends.enumerate_plugin_cameras(skip):
                cameras.append(
                    CameraInfo(
                        index=index,
                        name=cam.name,
                        resolutions=list(cam.resolutions) or list(CameraManager.COMMON_RESOLUTIONS),
                        max_fps=cam.max_fps,
                        is_available=True,
                    )
                )
        except Exception:  # noqa: BLE001 - a plugin must not break camera listing
            logger.exception("Listing plugin cameras failed")

        logger.info(f"Found {len(cameras)} camera(s)")
        return cameras

    def _try_connect_with_backend(
        self, backend: int, pixel_format: str | None = None, quick_test: bool = False
    ) -> bool:
        """
        Try to connect to the camera with a specific backend and pixel format.

        Args:
            backend: OpenCV backend (e.g., cv2.CAP_V4L2, cv2.CAP_ANY)
            pixel_format: Optional pixel format to try (e.g., "MJPG", "YUY2")
            quick_test: If True, use shorter timeout for faster fallback iteration

        Returns:
            True if connection successful and frames can be read
        """
        try:
            if self._capture is not None:
                self._capture.release()
                self._capture = None

            self._capture = cv2.VideoCapture(self._settings.camera_index, backend)

            if not self._capture.isOpened():
                logger.debug(f"Failed to open camera with backend {backend}")
                return False

            # Miniscope on Windows: skip ALL capture.set() calls to avoid native
            # DirectShow crashes (access violations / heap corruption).
            _skip_props = self._settings.miniscope_mode and sys.platform == "win32"
            # Read by the success log below on both branches; set only in the
            # first, it raised UnboundLocalError for a Windows miniscope, which
            # the grab loop swallowed, so this fallback could never succeed.
            format_to_use = None

            if not _skip_props:
                # Set buffer size (must be set early, before reading frames)
                buffer_size = self._settings.buffer_size
                self._capture.set(cv2.CAP_PROP_BUFFERSIZE, buffer_size)

                # Try the specified pixel format if provided (overrides settings)
                format_to_use = pixel_format if pixel_format else self._settings.pixel_format
                if format_to_use:
                    try:
                        fourcc = cv2.VideoWriter_fourcc(*format_to_use[:4])
                        self._capture.set(cv2.CAP_PROP_FOURCC, fourcc)

                        # For grayscale formats, disable RGB conversion
                        if format_to_use in ("Y800", "GREY", "Y8  ", "Y16 "):
                            self._capture.set(cv2.CAP_PROP_CONVERT_RGB, 0)
                    except Exception as e:
                        logger.debug(f"Failed to set pixel format {format_to_use}: {e}")

                # Apply settings (resolution, etc.)
                self._apply_camera_settings_basic()
            else:
                logger.info("Miniscope on Windows - skipping property configuration")
                self._target_frame_interval = 1.0 / max(self._settings.fps, 1)

            # Use shorter timeout for quick tests during fallback iteration
            if quick_test:
                timeout = 1.0  # 1 second for quick test
                max_attempts = 5
            else:
                timeout = self._settings.connection_timeout
                max_attempts = max(10, int(timeout / 0.1))

            wait_time = timeout / max_attempts

            # Warmup and verify we can actually read frames
            success_count = 0
            for _attempt in range(max_attempts):
                try:
                    if self._capture.grab():
                        ret, frame = self._capture.retrieve()
                        if ret and frame is not None:
                            success_count += 1
                            if success_count >= 2:  # Reduced from 3 to 2
                                backend_name = self._get_backend_name(backend)
                                format_desc = format_to_use or "default"
                                logger.info(
                                    f"Camera working with backend {backend_name}, format {format_desc}"
                                )
                                return True
                except Exception as e:
                    logger.debug(f"Frame grab error: {e}")
                time.sleep(wait_time)

            logger.debug(f"Camera opened but failed to read frames with backend {backend}")
            self._capture.release()
            self._capture = None
            return False

        except Exception as e:
            logger.debug(f"Connection attempt failed: {e}")
            if self._capture is not None:
                try:
                    self._capture.release()
                except Exception:
                    logger.debug("Capture release failed", exc_info=True)
                self._capture = None
            return False

    def _try_connect_with_fallbacks(self) -> bool:
        """
        Try connecting with multiple backends and pixel formats.

        On Windows, some USB cameras (like ANYMAZE) require specific backends
        or pixel formats to work properly. Grayscale cameras (Y800 format)
        need special handling.

        Returns:
            True if connection successful
        """
        # Get backends to try based on platform
        # Note: We exclude MSMF from grayscale attempts as it can crash with Y800 cameras
        if sys.platform == "win32":
            grayscale_backends = _get_windows_fallback_backends()  # DirectShow + AUTO only
        else:
            grayscale_backends = [_get_camera_backend()]

        # FIRST: Try specialized grayscale camera connection methods
        # This is most likely to work for scientific cameras like ANYMAZE
        # that use Y800/GREY format and don't support RGB conversion
        logger.info("Trying specialized grayscale camera connection methods...")
        for backend in grayscale_backends:
            backend_name = self._get_backend_name(backend)

            # Try the dedicated grayscale method
            try:
                logger.debug(f"Trying grayscale connection with {backend_name}")
                if self._try_connect_grayscale_camera(backend):
                    return True
            except Exception as e:
                logger.debug(f"Grayscale connection with {backend_name} failed: {e}")
                self._cleanup_capture()

            # Try the MODE-based connection
            try:
                logger.debug(f"Trying MODE-based connection with {backend_name}")
                if self._try_connect_with_mode_setting(backend):
                    return True
            except Exception as e:
                logger.debug(f"MODE-based connection with {backend_name} failed: {e}")
                self._cleanup_capture()

        # SECOND: Try standard connection with various pixel formats
        # Use only DirectShow for this - MSMF can crash with problematic cameras
        logger.info("Grayscale methods failed, trying standard connection...")

        # If user specified a pixel format, only try that
        if self._settings.pixel_format:
            formats_to_try = [self._settings.pixel_format]
        else:
            # Limit formats to try for faster iteration
            formats_to_try = [None, "MJPG", "YUY2"]

        # Only use DirectShow for standard connection attempts on Windows
        if sys.platform == "win32":
            standard_backends = [cv2.CAP_DSHOW]
        else:
            standard_backends = [_get_camera_backend()]

        for backend in standard_backends:
            backend_name = self._get_backend_name(backend)
            for pixel_format in formats_to_try:
                format_desc = pixel_format or "default"

                try:
                    logger.debug(f"Trying backend {backend_name} with format {format_desc}")
                    if self._try_connect_with_backend(backend, pixel_format, quick_test=True):
                        # Store the working format for future reference
                        if pixel_format and not self._settings.pixel_format:
                            logger.info(f"Auto-detected working pixel format: {pixel_format}")
                        return True
                except Exception as e:
                    logger.debug(f"Backend {backend_name} with {format_desc} failed: {e}")
                    self._cleanup_capture()
                    continue

        return False

    def _cleanup_capture(self) -> None:
        """Safely release the capture object."""
        if self._capture is not None:
            try:
                self._capture.release()
            except Exception:
                logger.debug("Capture release failed", exc_info=True)
            self._capture = None

    def _try_connect_grayscale_camera(self, backend: int) -> bool:
        """
        Specialized connection method for grayscale cameras like ANYMAZE.

        Grayscale cameras (Y800/GREY format) often fail with OpenCV's default
        format negotiation because the backends request RGB32 which these
        cameras don't support.

        Args:
            backend: OpenCV backend to use (CAP_DSHOW recommended for grayscale)

        Returns:
            True if connection successful
        """
        backend_name = self._get_backend_name(backend)
        logger.info(f"Trying grayscale connection with {backend_name}...")

        try:
            if self._capture is not None:
                self._capture.release()
                self._capture = None

            # Open the camera
            self._capture = cv2.VideoCapture(self._settings.camera_index, backend)

            if not self._capture.isOpened():
                logger.info(
                    f"Camera {self._settings.camera_index} failed to open with {backend_name}"
                )
                return False

            logger.info(f"Camera opened with {backend_name}, configuring...")

            # Miniscope on Windows: use the exact Bonsai.Miniscope initialization
            # sequence. Only set the properties Bonsai sets (FrameWidth, FrameHeight,
            # Saturation) and skip everything else (FPS, FOURCC, BUFFERSIZE,
            # CONVERT_RGB, HW_ACCELERATION) which can cause DirectShow crashes.
            if self._settings.miniscope_mode and sys.platform == "win32":
                logger.info("Miniscope on Windows - using Bonsai initialization sequence")

                # Step 1: SERDES + DAQ + EWL initialization (I2C via Contrast/Gamma/Sharpness)
                _init_miniscope_v4_serdes(self._capture)

                # Step 2: Set resolution (Bonsai uses 608x608 for V4)
                width, height = self._settings.resolution
                self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

                # Step 3: Start acquisition (Saturation=1 triggers the camera)
                self._capture.set(cv2.CAP_PROP_SATURATION, 1)

                time.sleep(0.5)

                # Step 4: Verify frames
                for attempt in range(15):
                    try:
                        ret, frame = self._capture.read()
                        if ret and frame is not None and frame.size > 0:
                            logger.info(
                                f"Miniscope frame OK (attempt {attempt + 1}): "
                                f"shape={frame.shape}, dtype={frame.dtype}"
                            )
                            return True
                    except Exception as e:
                        logger.debug(f"Miniscope read attempt {attempt + 1}: {e}")
                    time.sleep(0.1)

                logger.info("Miniscope initialization failed - no frames")
                self._capture.release()
                self._capture = None
                return False

            # Disable hardware acceleration first (MSMF issue workaround)
            try:
                self._capture.set(cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE)
            except Exception:
                # Property might not exist in older OpenCV
                logger.debug("Could not disable HW acceleration", exc_info=True)

            # Set resolution
            width, height = self._settings.resolution
            logger.info(f"Setting resolution to {width}x{height}...")
            self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

            # Skip CAP_PROP_FPS on Windows - some DirectShow drivers (especially
            # miniscopes) crash with heap corruption when this property is set.
            # FPS is enforced via software throttle in the capture loop instead.
            if sys.platform != "win32":
                self._capture.set(cv2.CAP_PROP_FPS, self._settings.fps)

            # Try setting Y800/GREY format explicitly
            for fourcc_str in ["Y800", "GREY"]:
                try:
                    fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
                    if self._capture.set(cv2.CAP_PROP_FOURCC, fourcc):
                        logger.info(f"Set FOURCC to {fourcc_str}")
                        break
                except Exception as e:
                    logger.debug(f"Failed to set FOURCC {fourcc_str}: {e}")

            # Disable RGB conversion - critical for Y800 cameras
            self._capture.set(cv2.CAP_PROP_CONVERT_RGB, 0)

            # Set buffer size - try larger buffer for problematic cameras
            self._capture.set(cv2.CAP_PROP_BUFFERSIZE, 4)

            # Give camera time to initialize stream
            time.sleep(1.0)

            # Log current camera state
            actual_w = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = self._capture.get(cv2.CAP_PROP_FPS)
            actual_fourcc = int(self._capture.get(cv2.CAP_PROP_FOURCC))
            fourcc_chars = "".join([chr((actual_fourcc >> 8 * i) & 0xFF) for i in range(4)])
            logger.info(
                f"Camera reports: {actual_w}x{actual_h} @ {actual_fps}fps, format={fourcc_chars}"
            )

            # Try to read frames - try both read() and grab()/retrieve()
            logger.info("Reading test frames...")
            success_count = 0

            # First try direct read()
            for attempt in range(15):
                try:
                    # Time the read itself, not the retry sleep below. A healthy
                    # camera returns a buffered frame in about a millisecond; one
                    # whose exposure has run long blocks for the whole exposure,
                    # and that difference is the only warning before it fails to
                    # stream. Two cameras on an eight-camera rig blocked for
                    # 1000 ms each here -- visible in the timestamps, but only if
                    # you went looking, because nothing measured it.
                    read_started = time.monotonic()
                    ret, frame = self._capture.read()
                    read_ms = (time.monotonic() - read_started) * 1000.0
                    if ret and frame is not None and frame.size > 0:
                        success_count += 1
                        logger.info(
                            f"Frame {success_count} via read(): shape={frame.shape}, "
                            f"dtype={frame.dtype}, took {read_ms:.0f} ms"
                        )
                        self._warn_if_slow(read_ms)
                        if success_count >= 2:
                            logger.info(
                                f"Grayscale camera connected via {backend_name}: "
                                f"{actual_w}x{actual_h}, format={fourcc_chars}, frame_shape={frame.shape}"
                            )
                            return True
                    else:
                        if attempt < 3:
                            logger.debug(f"read() returned empty on attempt {attempt + 1}")
                except Exception as e:
                    logger.debug(f"read() error on attempt {attempt + 1}: {e}")
                time.sleep(0.1)

            # If read() failed, try grab()/retrieve()
            if success_count == 0:
                logger.info("Trying grab/retrieve method...")
                for _attempt in range(10):
                    try:
                        if self._capture.grab():
                            ret, frame = self._capture.retrieve()
                            if ret and frame is not None and frame.size > 0:
                                success_count += 1
                                logger.info(
                                    f"Frame {success_count} via grab/retrieve: shape={frame.shape}"
                                )
                                if success_count >= 2:
                                    logger.info(
                                        f"Grayscale camera connected via {backend_name}: "
                                        f"{actual_w}x{actual_h}, format={fourcc_chars}"
                                    )
                                    return True
                    except Exception as e:
                        logger.debug(f"grab/retrieve error: {e}")
                    time.sleep(0.1)

            logger.info(
                f"Failed to read frames with {backend_name} (got {success_count} successful reads)"
            )

            # Last resort: try minimal configuration (just open and read)
            logger.info("Trying minimal configuration (no property changes)...")
            self._capture.release()
            self._capture = cv2.VideoCapture(self._settings.camera_index, backend)

            if self._capture.isOpened():
                time.sleep(0.5)
                for _attempt in range(10):
                    ret, frame = self._capture.read()
                    if ret and frame is not None and frame.size > 0:
                        logger.info(
                            f"Minimal config SUCCESS: frame shape={frame.shape}, dtype={frame.dtype}"
                        )
                        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._settings.resolution[0])
                        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._settings.resolution[1])
                        return True
                    time.sleep(0.1)
                logger.info("Minimal configuration also failed")

            # Final attempt: try WITH RGB conversion enabled (opposite of grayscale mode)
            logger.info("Trying with forced RGB conversion...")
            self._capture.release()
            self._capture = cv2.VideoCapture(self._settings.camera_index, backend)

            if self._capture.isOpened():
                self._capture.set(cv2.CAP_PROP_CONVERT_RGB, 1)  # Force RGB conversion
                self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._settings.resolution[0])
                self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._settings.resolution[1])
                time.sleep(0.5)
                for _attempt in range(10):
                    ret, frame = self._capture.read()
                    if ret and frame is not None and frame.size > 0:
                        logger.info(
                            f"RGB conversion SUCCESS: frame shape={frame.shape}, dtype={frame.dtype}"
                        )
                        return True
                    time.sleep(0.1)
                logger.info("RGB conversion mode also failed")

            # Try FFmpeg DirectShow device input via OpenCV
            if sys.platform == "win32":
                # Opening by name: only FFmpeg's own listing is in DirectShow
                # index order (the WMI fallback labels would pick another camera).
                camera_names = _get_dshow_camera_names()
                if self._settings.camera_index < len(camera_names):
                    device_name = camera_names[self._settings.camera_index]
                    # Same-named cameras (two identical USB models): "video=<name>"
                    # opens the first, so say which one by its number among them.
                    device_number = camera_names[: self._settings.camera_index].count(device_name)
                    logger.info(f"Trying FFmpeg DirectShow input: video={device_name}")
                    self._cleanup_capture()  # the RGB-conversion attempt's handle
                    # OpenCV's FFmpeg URL cannot carry the device number.
                    self._capture = (
                        cv2.VideoCapture(f"video={device_name}", cv2.CAP_FFMPEG)
                        if device_number == 0
                        else None
                    )
                    if self._capture is not None and self._capture.isOpened():
                        time.sleep(0.5)
                        for _attempt in range(10):
                            ret, frame = self._capture.read()
                            if ret and frame is not None and frame.size > 0:
                                logger.info(f"FFmpeg dshow SUCCESS: frame shape={frame.shape}")
                                return True
                            time.sleep(0.1)
                        logger.info("FFmpeg dshow input also failed")
                        self._capture.release()

                    # Final fallback: Use external FFmpeg process
                    logger.info(f"Trying external FFmpeg capture for '{device_name}'...")
                    width, height = self._settings.resolution
                    ffmpeg_cap = FFmpegCapture(
                        device_name,
                        width,
                        height,
                        self._settings.fps,
                        device_number=device_number,
                    )
                    if ffmpeg_cap.open():
                        # Test reading frames
                        for _attempt in range(5):
                            ret, frame = ffmpeg_cap.read()
                            if ret and frame is not None:
                                logger.info(
                                    f"FFmpeg external capture SUCCESS: frame shape={frame.shape}"
                                )
                                self._capture = ffmpeg_cap  # Use FFmpegCapture as capture source
                                self._using_ffmpeg = True
                                return True
                            time.sleep(0.2)
                        logger.info("External FFmpeg capture failed to read frames")
                        ffmpeg_cap.release()
                    else:
                        logger.info(
                            "External FFmpeg capture failed to start (is FFmpeg installed?)"
                        )

            if self._capture is not None:
                try:
                    self._capture.release()
                except Exception:
                    logger.debug("Capture release failed", exc_info=True)
            self._capture = None
            return False

        except Exception as e:
            logger.debug(f"Grayscale camera connection failed: {e}")
            if self._capture is not None:
                try:
                    self._capture.release()
                except Exception:
                    logger.debug("Capture release failed", exc_info=True)
                self._capture = None
            return False

    def _try_connect_with_mode_setting(self, backend: int) -> bool:
        """
        Try connecting with CAP_PROP_MODE set for grayscale.

        Some cameras respond to the MODE property for format selection.

        Args:
            backend: OpenCV backend to use

        Returns:
            True if connection successful
        """
        # Miniscope on Windows: this method relies on capture.set() which can
        # crash the DirectShow driver with native access violations. Skip it.
        if self._settings.miniscope_mode and sys.platform == "win32":
            return False

        try:
            if self._capture is not None:
                self._capture.release()
                self._capture = None

            self._capture = cv2.VideoCapture(self._settings.camera_index, backend)

            if not self._capture.isOpened():
                return False

            # Try different mode values that might select grayscale
            # Mode values are backend-specific but worth trying
            for mode in [0, 1, 2]:
                self._capture.set(cv2.CAP_PROP_MODE, mode)
                self._capture.set(cv2.CAP_PROP_CONVERT_RGB, 0)

                # Try to read a frame
                ret, frame = self._capture.read()
                if ret and frame is not None:
                    logger.info(
                        f"Camera connected with MODE={mode} via {self._get_backend_name(backend)}"
                    )
                    return True

            self._capture.release()
            self._capture = None
            return False

        except Exception as e:
            logger.debug(f"Mode setting connection failed: {e}")
            if self._capture is not None:
                try:
                    self._capture.release()
                except Exception:
                    logger.debug("Capture release failed", exc_info=True)
                self._capture = None
            return False

    @staticmethod
    def _get_backend_name(backend: int) -> str:
        """Get human-readable name for a backend ID."""
        backend_names = {
            cv2.CAP_DSHOW: "DirectShow",
            cv2.CAP_MSMF: "MediaFoundation",
            cv2.CAP_FFMPEG: "FFmpeg",
            cv2.CAP_V4L2: "V4L2",
            cv2.CAP_ANY: "Auto",
        }
        return backend_names.get(backend, f"Backend_{backend}")

    def _try_connect_picamera2(self) -> bool:
        """
        Try to connect using picamera2 (for Raspberry Pi camera modules).

        Returns:
            True if connection successful and frames can be read
        """
        global _picamera2_available, _Picamera2

        # Lazy import of picamera2 to avoid crashes from numpy version conflicts
        if _picamera2_available is None:
            try:
                from picamera2 import Picamera2

                _Picamera2 = Picamera2
                _picamera2_available = True
                logger.debug("picamera2 imported successfully")
            except (ImportError, ValueError) as e:
                logger.debug(f"picamera2 not available: {e}")
                _picamera2_available = False

        if not _picamera2_available:
            logger.debug("picamera2 not available")
            return False

        try:
            # Clean up any existing capture
            if self._capture is not None:
                self._capture.release()
                self._capture = None

            if self._picamera2 is not None:
                self._picamera2.close()
                self._picamera2 = None

            # Create Picamera2 instance
            self._picamera2 = _Picamera2()

            # Configure for video capture
            width, height = self._settings.resolution
            config = self._picamera2.create_video_configuration(
                main={"size": (width, height), "format": "RGB888"},
                controls={"FrameRate": self._settings.fps},
            )
            self._picamera2.configure(config)

            # Start the camera
            self._picamera2.start()
            time.sleep(0.5)  # Give camera time to warm up

            # Verify we can capture frames
            for _ in range(5):
                frame = self._picamera2.capture_array()
                if frame is not None and frame.size > 0:
                    # Update resolution to actual
                    self._settings.resolution = (frame.shape[1], frame.shape[0])
                    self._using_picamera2 = True
                    logger.info(f"picamera2 working: {self._settings.resolution}")
                    return True
                time.sleep(0.1)

            # Failed to get frames
            self._picamera2.close()
            self._picamera2 = None
            return False

        except Exception as e:
            logger.debug(f"picamera2 failed: {e}")
            if self._picamera2 is not None:
                try:
                    self._picamera2.close()
                except Exception:
                    logger.debug("picamera2 close failed", exc_info=True)
                self._picamera2 = None
            return False

    def connect(self, settings: CameraSettings | None = None) -> bool:
        """
        Connect to a camera with given settings.

        Args:
            settings: Camera settings to apply, or None for defaults

        Returns:
            True if connection successful
        """
        # Unconditional: a stalled stream is in ERROR, not STREAMING, and its
        # loop must still be stopped before the handles go.
        self.stop_streaming()
        self._release_handles()

        self._state = CameraState.CONNECTING

        if settings is not None:
            self._settings = settings

        if camera_backends.is_plugin_index(self._settings.camera_index):
            return self._connect_plugin_camera()

        try:
            # Miniscope wake-up sequence (Linux only - v4l2-ctl doesn't exist on Windows)
            # On Windows, miniscope control is done via OpenCV properties after connection
            if self._settings.miniscope_mode and sys.platform != "win32":
                logger.info("Miniscope mode enabled - running wake-up sequence")
                _wake_up_miniscope(self._settings.camera_index)

            # Use platform-appropriate backend
            backend = _get_camera_backend()
            force_backend = self._settings.force_backend

            # Check if user forced a specific backend
            if force_backend == "picamera2":
                logger.info("Forcing picamera2 backend")
                if self._try_connect_picamera2():
                    self._state = CameraState.CONNECTED
                    logger.info("Connected to Pi camera via picamera2")
                    return True
                self._state = CameraState.ERROR
                return False
            elif force_backend == "v4l2":
                logger.info("Forcing V4L2 backend")
                backend = cv2.CAP_V4L2
            elif force_backend == "msmf":
                logger.info("Forcing Microsoft Media Foundation backend")
                backend = cv2.CAP_MSMF
            elif force_backend == "dshow":
                logger.info("Forcing DirectShow backend")
                backend = cv2.CAP_DSHOW

            # For Windows with forced backend, try grayscale methods
            if sys.platform == "win32" and force_backend in ("msmf", "dshow"):
                logger.info(f"Trying {force_backend.upper()} with grayscale camera methods...")
                connected = False

                if self._try_connect_grayscale_camera(backend):
                    logger.info(f"Connected via {force_backend.upper()} grayscale method")
                    connected = True
                elif self._try_connect_with_mode_setting(backend):
                    logger.info(f"Connected via {force_backend.upper()} MODE setting")
                    connected = True
                elif self._try_connect_with_backend(backend):
                    logger.info(f"Connected via {force_backend.upper()} standard method")
                    connected = True

                if connected:
                    pass  # Continue to miniscope controls
                else:
                    self._state = CameraState.ERROR
                    logger.error(f"Failed to connect with {force_backend.upper()}")
                    return False

            # On Raspberry Pi, only try picamera2 for camera index 0 (Pi Camera module)
            # USB cameras (miniscopes, webcams) should use V4L2 directly
            if _is_raspberry_pi() and force_backend is None:
                if self._settings.camera_index == 0:
                    logger.info("Raspberry Pi detected, trying picamera2 for camera 0")
                    if self._try_connect_picamera2():
                        self._state = CameraState.CONNECTED
                        logger.info("Connected to Pi camera via picamera2")
                        return True
                    logger.info("picamera2 failed, falling back to V4L2")
                else:
                    logger.info(
                        f"Camera index {self._settings.camera_index} - using V4L2 (USB camera)"
                    )

            # Try connecting with the preferred backend
            # On Windows, use fallback logic to try multiple backends/formats
            if sys.platform == "win32" and force_backend is None:
                logger.info("Windows detected - trying multiple backends and pixel formats")
                if not self._try_connect_with_fallbacks():
                    self._state = CameraState.ERROR
                    logger.error("Failed to connect camera with any backend/format combination")
                    return False
            elif sys.platform == "win32" and force_backend in ("msmf", "dshow"):
                pass  # Already handled above
            elif not self._try_connect_with_backend(backend):
                # If V4L2 failed on Linux, try CAP_ANY as fallback
                if backend == cv2.CAP_V4L2:
                    logger.info("V4L2 failed, trying auto-detect backend")
                    if not self._try_connect_with_backend(cv2.CAP_ANY):
                        self._state = CameraState.ERROR
                        return False
                else:
                    self._state = CameraState.ERROR
                    return False

            # Every connect path sets only resolution and fps; the saved image
            # controls reached the camera only after the settings dialog's OK,
            # so a reopened experiment recorded with whatever the camera had.
            if self._capture is not None and not self._using_ffmpeg:
                self._apply_image_controls()

            # Apply miniscope controls after camera is open
            if self._settings.miniscope_mode:
                if sys.platform == "win32" and self._capture is not None:
                    # Windows: SERDES/EWL init already done during connection.
                    # Just set LED and EWL focus to user-configured values.
                    try:
                        _set_miniscope_led_opencv(self._capture, self._settings.led_power)
                    except Exception as e:
                        logger.warning(f"Miniscope LED set failed: {e}")
                    try:
                        _set_miniscope_ewl_opencv(self._capture, self._settings.ewl_focus)
                    except Exception as e:
                        logger.warning(f"Miniscope EWL focus set failed: {e}")
                else:
                    # Linux: Use v4l2-ctl based control
                    _apply_miniscope_controls(self._settings.camera_index, self._settings)
                    _apply_miniscope_hardware_controls(self._settings.camera_index, self._settings)

            self._state = CameraState.CONNECTED
            logger.info(f"Connected to camera {self._settings.camera_index}")
            return True

        except Exception as e:
            logger.error(f"Camera connection error: {e}")
            self._state = CameraState.ERROR
            return False

    def _connect_plugin_camera(self) -> bool:
        """Open a camera from a plugin backend (see ``glider.vision.camera_backends``).

        The capture it returns is shaped like ``cv2.VideoCapture`` and the
        backend has already set resolution and frame rate, so only the size it
        delivers is read back and the image controls applied.
        """
        index = self._settings.camera_index
        capture = camera_backends.open_plugin_camera(index, self._settings)
        if capture is None or not capture.isOpened():
            if capture is not None:
                try:
                    capture.release()
                except Exception:
                    logger.debug("Releasing a failed plugin capture failed", exc_info=True)
            self._state = CameraState.ERROR
            logger.error(f"Plugin camera {index} could not be opened")
            return False
        self._capture = capture
        self._hardware_paced = True
        try:
            w = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if w > 0 and h > 0 and (w, h) != tuple(self._settings.resolution):
                logger.info(
                    f"Camera {index}: delivers {w}x{h} "
                    f"(requested {self._settings.resolution[0]}x{self._settings.resolution[1]})"
                )
                self._settings.resolution = (w, h)
        except Exception:
            logger.debug("Reading a plugin camera's size failed", exc_info=True)
        self._target_frame_interval = 1.0 / max(self._settings.fps, 1)
        self._apply_image_controls()
        self._state = CameraState.CONNECTED
        logger.info(f"Connected to camera {index} via {capture.getBackendName()}")
        return True

    def _release_handles(self) -> None:
        """Release the OpenCV capture and picamera2 and clear their flags.

        connect() used to release only the capture, leaving _using_picamera2
        set, and the capture loop prefers the picamera2 branch.

        A capture loop that outlived stop_streaming's join is still inside
        grab() on these handles, and releasing a capture under a read crashes
        some backends. Those are parked and released by the loop as it exits.
        """
        loop = self._capture_thread
        if loop is not None and loop.is_alive() and loop is not threading.current_thread():
            with self._lock:
                self._orphaned_handles += [h for h in (self._capture, self._picamera2) if h]
            self._capture = None
            self._picamera2 = None
            self._using_ffmpeg = False
            self._using_picamera2 = False
            self._hardware_paced = False
            return
        if self._capture is not None:
            try:
                self._capture.release()
            except Exception:
                logger.debug("Capture release failed", exc_info=True)
            self._capture = None
        self._using_ffmpeg = False
        self._hardware_paced = False

        if self._picamera2 is not None:
            try:
                self._picamera2.close()
            except Exception:
                logger.debug("picamera2 close failed", exc_info=True)
            self._picamera2 = None
        self._using_picamera2 = False

    def disconnect(self) -> None:
        """Disconnect from the current camera."""
        self.stop_streaming()
        self._release_handles()

        self._state = CameraState.DISCONNECTED
        self._last_frame = None
        logger.info("Camera disconnected")

    def start_streaming(self) -> bool:
        """
        Start capturing frames in background thread.

        Returns:
            True if streaming started successfully
        """
        if self._state == CameraState.STREAMING:
            return True

        # A loop that outlived stop_streaming's join (blocked in a slow read)
        # still owns the device; a second loop would read it concurrently.
        old = self._capture_thread
        if old is not None and old.is_alive():
            old.join(timeout=2.0)
            if old.is_alive():
                logger.error("Cannot start streaming: the previous capture loop is still running")
                return False
        self._capture_thread = None

        # Check if we have a valid capture source
        has_capture = self._capture is not None and self._capture.isOpened()
        has_picamera2 = self._using_picamera2 and self._picamera2 is not None

        if not has_capture and not has_picamera2:
            logger.error("Cannot start streaming: camera not connected")
            return False

        self._running = True
        self._capture_thread = threading.Thread(
            target=self._capture_loop, daemon=True, name="CameraCapture"
        )
        self._capture_thread.start()

        self._state = CameraState.STREAMING
        logger.info("Camera streaming started")
        return True

    def stop_streaming(self) -> None:
        """Stop frame capture."""
        if not self._running and self._capture_thread is None:
            return

        self._running = False

        if self._capture_thread is not None:
            self._capture_thread.join(timeout=2.0)
            if self._capture_thread.is_alive():
                # Keep the reference so start_streaming won't spawn a second
                # loop beside it (it re-joins and refuses if still alive).
                logger.warning("Capture loop did not stop within 2 s (blocked in a read)")
            else:
                self._capture_thread = None

        # Clear queue
        while not self._frame_queue.empty():
            try:
                self._frame_queue.get_nowait()
            except Empty:
                break

        if self._state == CameraState.STREAMING:
            self._state = CameraState.CONNECTED

        logger.info("Camera streaming stopped")

    def get_frame(self) -> tuple[np.ndarray, float] | None:
        """
        Get the latest frame (non-blocking).

        Returns:
            Tuple of (frame, timestamp) or None if no frame available
        """
        try:
            return self._frame_queue.get_nowait()
        except Empty:
            # Return last frame if available
            if self._last_frame is not None:
                return (self._last_frame.copy(), self._last_timestamp)
            return None

    def on_frame(self, callback: Callable[[np.ndarray, float], None]) -> None:
        """
        Register callback for each new frame.

        Args:
            callback: Function called with (frame, timestamp) for each frame
        """
        with self._lock:
            self._frame_callbacks.append(callback)

    def remove_frame_callback(self, callback: Callable[[np.ndarray, float], None]) -> None:
        """Remove a frame callback."""
        with self._lock:
            if callback in self._frame_callbacks:
                self._frame_callbacks.remove(callback)

    def on_error(self, callback: Callable[[str], None]) -> None:
        """Register ``callback(message)`` for a stream that stopped delivering.

        Fired from the capture thread when no frame has arrived for
        ``_STALL_TIMEOUT_S`` (unplugged camera) or the capture loop crashed;
        the state is then ERROR. Recorders keep running on a stalled camera
        and write nothing, so whoever owns the run should subscribe.
        """
        with self._lock:
            self._error_callbacks.append(callback)

    def _notify_error(self, message: str) -> None:
        logger.error(f"Camera {self._settings.camera_index}: {message}")
        with self._lock:
            callbacks = list(self._error_callbacks)
        for callback in callbacks:
            try:
                callback(message)
            except Exception:
                logger.exception("Camera error callback raised")

    def apply_settings(self, settings: CameraSettings, *, allow_restart: bool = True) -> set[str]:
        """
        Apply new camera settings.

        Settings that shape the stream (``STREAM_FIELDS``) are only taken by a
        reconnect: setting them on a capture another thread is reading from
        raced its grab(), and the external-FFmpeg capture stalled outright.
        Image controls are set on the open camera.

        Args:
            settings: New settings to apply
            allow_restart: False while a recording takes this camera's frames:
                stream fields are then left as they are (a new size makes the
                writer reject every later frame; a new rate puts two rates in
                one file), and returned.

        Returns:
            The stream fields that changed but were not applied.
        """
        old = self._settings
        changed = {
            f.name
            for f in dataclasses.fields(settings)
            if getattr(old, f.name) != getattr(settings, f.name)
        }
        stream_changed = changed & STREAM_FIELDS
        if stream_changed and not allow_restart:
            settings = dataclasses.replace(
                settings, **{name: getattr(old, name) for name in stream_changed}
            )
            refused, stream_changed = stream_changed, set()
        else:
            refused = set()
        self._settings = settings

        # A new camera is connected whether or not the old one was; other
        # stream changes restart a camera that is open. picamera2 has no
        # OpenCV capture to set anything on, so it always reconnects.
        connected = self._state in (CameraState.CONNECTED, CameraState.STREAMING, CameraState.ERROR)
        restart = "camera_index" in stream_changed or (
            connected and (bool(stream_changed) or (self._using_picamera2 and bool(changed)))
        )
        if restart:
            was_streaming = self._state == CameraState.STREAMING
            self.disconnect()
            self.connect(settings)
            if was_streaming:
                self.start_streaming()
            return refused

        if self._capture is not None and self._capture.isOpened():
            self._apply_image_controls()
        if (
            self._settings.miniscope_mode
            and sys.platform != "win32"
            and connected
            and changed & _MINISCOPE_V4L2_FIELDS
        ):
            # Linux miniscope controls go through v4l2-ctl, at connect only.
            _apply_miniscope_controls(self._settings.camera_index, self._settings)
            _apply_miniscope_hardware_controls(self._settings.camera_index, self._settings)
        return refused

    def _apply_image_controls(self) -> None:
        """Set exposure, brightness, contrast, saturation and focus on the open capture."""
        if self._capture is None:
            return
        # Miniscope on Windows: no capture.set() (native DirectShow crashes).
        if self._settings.miniscope_mode and sys.platform == "win32":
            return
        try:
            auto, manual = _auto_exposure_values(self._capture)
            if self._settings.auto_exposure:
                self._capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, auto)
            else:
                self._capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, manual)
                self._capture.set(cv2.CAP_PROP_EXPOSURE, self._settings.exposure)
            self._capture.set(cv2.CAP_PROP_BRIGHTNESS, self._settings.brightness)
            self._capture.set(cv2.CAP_PROP_CONTRAST, self._settings.contrast)
            self._capture.set(cv2.CAP_PROP_SATURATION, self._settings.saturation)
            self._capture.set(cv2.CAP_PROP_AUTOFOCUS, 1 if self._settings.auto_focus else 0)
        except Exception as e:
            # A camera that rejects a property must not fail the connect.
            logger.warning(f"Camera {self._settings.camera_index}: image controls not set: {e}")

    def _apply_camera_settings_basic(self) -> None:
        """Apply basic camera settings (resolution, fps) without changing pixel format."""
        if self._capture is None:
            return

        # Always update software FPS throttle
        self._target_frame_interval = 1.0 / max(self._settings.fps, 1)

        # Miniscope on Windows: skip capture.set() calls to avoid native
        # DirectShow crashes (access violations / heap corruption).
        if self._settings.miniscope_mode and sys.platform == "win32":
            return

        # Resolution
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._settings.resolution[0])
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._settings.resolution[1])

        # FPS - skip on Windows where DirectShow drivers can crash on this property
        if sys.platform != "win32":
            self._capture.set(cv2.CAP_PROP_FPS, self._settings.fps)

        # Verify resolution
        actual_w = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if (actual_w, actual_h) != self._settings.resolution:
            logger.debug(f"Requested {self._settings.resolution}, got ({actual_w}, {actual_h})")
            self._settings.resolution = (actual_w, actual_h)

    def _apply_camera_settings(self) -> None:
        """Apply current settings to the camera."""
        if self._capture is None:
            return

        # Always update software FPS throttle
        self._target_frame_interval = 1.0 / max(self._settings.fps, 1)

        # Miniscope on Windows: skip capture.set() calls to avoid native
        # DirectShow crashes (access violations / heap corruption).
        if self._settings.miniscope_mode and sys.platform == "win32":
            return

        # Set pixel format FIRST (before resolution) - important for miniscopes
        if self._settings.pixel_format:
            try:
                fourcc = cv2.VideoWriter_fourcc(*self._settings.pixel_format)
                self._capture.set(cv2.CAP_PROP_FOURCC, fourcc)
                logger.debug(f"Set pixel format to {self._settings.pixel_format}")
            except Exception as e:
                logger.warning(f"Failed to set pixel format {self._settings.pixel_format}: {e}")
        elif sys.platform == "linux":
            # On Linux with V4L2, try MJPEG format for better compatibility
            # Some cameras don't support it, so we don't fail if it doesn't work
            try:
                fourcc = cv2.VideoWriter_fourcc(*"MJPG")
                self._capture.set(cv2.CAP_PROP_FOURCC, fourcc)
            except Exception:
                # Camera may not support MJPEG, that's okay
                logger.debug("Camera rejected MJPEG fourcc", exc_info=True)

        # Resolution
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._settings.resolution[0])
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._settings.resolution[1])

        # FPS - skip on Windows where DirectShow drivers can crash on this property
        if sys.platform != "win32":
            self._capture.set(cv2.CAP_PROP_FPS, self._settings.fps)
        # Update software FPS throttle (enforces FPS on all platforms)
        self._target_frame_interval = 1.0 / max(self._settings.fps, 1)

        self._apply_image_controls()

        # Verify resolution
        actual_w = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if (actual_w, actual_h) != self._settings.resolution:
            logger.warning(f"Requested {self._settings.resolution}, got ({actual_w}, {actual_h})")
            self._settings.resolution = (actual_w, actual_h)

        logger.debug(
            f"Applied camera settings: {self._settings.resolution} @ {self._settings.fps}fps"
        )

    def set_led_power(self, power_percent: int) -> bool:
        """
        Set Miniscope LED power (0-100%).

        Can be called while streaming to adjust LED brightness on-the-fly.

        Args:
            power_percent: LED power 0-100 (0=off, 100=max).

        Returns:
            True if the I2C command was sent successfully.

        Raises:
            ValueError: if ``power_percent`` is not an int in
                ``[MINISCOPE_LED_MIN, MINISCOPE_LED_MAX]``. Validating at
                the public API guarantees the operator's slider value and
                the physical LED match — prior versions silently clamped
                inside internal helpers, so the GUI / saved file said one
                thing while the LED ran at another.
        """
        if not isinstance(power_percent, int) or isinstance(power_percent, bool):
            raise ValueError(
                f"LED power must be an int in [{MINISCOPE_LED_MIN}, "
                f"{MINISCOPE_LED_MAX}], got {type(power_percent).__name__}"
            )
        if not (MINISCOPE_LED_MIN <= power_percent <= MINISCOPE_LED_MAX):
            raise ValueError(
                f"LED power {power_percent} outside safe range "
                f"[{MINISCOPE_LED_MIN}, {MINISCOPE_LED_MAX}]"
            )

        if not self._settings.miniscope_mode:
            logger.warning("LED control requires miniscope mode to be enabled")
            return False

        self._settings.led_power = power_percent

        # Use OpenCV method on Windows when capture is available
        if sys.platform == "win32" and self._capture is not None:
            return _set_miniscope_led_opencv(self._capture, power_percent)
        else:
            return _set_miniscope_led(self._settings.camera_index, power_percent)

    def set_ewl_focus(self, focus_value: int) -> bool:
        """
        Set Miniscope electrowetting lens focus (0-255, 128 = neutral).

        Can be called while streaming to adjust focus on-the-fly.

        Args:
            focus_value: Focus position 0-255 (byte register width; 128 is
                the lens-neutral position).

        Returns:
            True if the I2C command was sent successfully.

        Raises:
            ValueError: if ``focus_value`` is not an int in
                ``[MINISCOPE_EWL_MIN, MINISCOPE_EWL_MAX]``. Validating at
                the public API keeps the slider, the saved-file value, and
                the actual lens voltage in agreement.
        """
        if not isinstance(focus_value, int) or isinstance(focus_value, bool):
            raise ValueError(
                f"EWL focus must be an int in [{MINISCOPE_EWL_MIN}, "
                f"{MINISCOPE_EWL_MAX}], got {type(focus_value).__name__}"
            )
        if not (MINISCOPE_EWL_MIN <= focus_value <= MINISCOPE_EWL_MAX):
            raise ValueError(
                f"EWL focus {focus_value} outside safe range "
                f"[{MINISCOPE_EWL_MIN}, {MINISCOPE_EWL_MAX}]"
            )

        if not self._settings.miniscope_mode:
            logger.warning("EWL focus control requires miniscope mode to be enabled")
            return False

        self._settings.ewl_focus = focus_value

        # Use OpenCV method on Windows when capture is available
        if sys.platform == "win32" and self._capture is not None:
            return _set_miniscope_ewl_opencv(self._capture, focus_value)
        else:
            return _set_miniscope_ewl_focus(self._settings.camera_index, focus_value)

    def init_ewl(self) -> bool:
        """
        Initialize the EWL driver.

        Should be called after connecting to the miniscope and before
        adjusting EWL focus for the first time.

        Returns:
            True if initialization was successful
        """
        if not self._settings.miniscope_mode:
            logger.warning("EWL init requires miniscope mode to be enabled")
            return False

        # Only available on Windows with OpenCV
        if sys.platform == "win32" and self._capture is not None:
            return _init_miniscope_ewl_opencv(self._capture)
        else:
            # Linux doesn't need explicit init
            return True

    #: Seconds between miniscope darkness kicks.
    _MINISCOPE_KICK_INTERVAL_S = 10.0

    def _kick_miniscope(self, mean_brightness: float) -> None:
        """Wake a dark miniscope's LED, off the capture thread and rate-limited.

        The wake-up is four v4l2-ctl processes and a 0.1 s sleep; run inside
        the capture loop it missed frames in bursts. It also overwrites
        brightness, saturation and exposure with fixed values, so the user's
        controls are put back afterwards.
        """
        now = time.monotonic()
        if now - self._last_miniscope_kick < self._MINISCOPE_KICK_INTERVAL_S:
            return
        kicker = self._miniscope_kicker
        if kicker is not None and kicker.is_alive():
            return
        self._last_miniscope_kick = now
        logger.warning(f"Miniscope darkness detected ({mean_brightness:.2f}) - kicking LED")
        index, settings = self._settings.camera_index, self._settings

        def _kick() -> None:
            _wake_up_miniscope(index)
            _apply_miniscope_controls(index, settings)

        self._miniscope_kicker = threading.Thread(target=_kick, name="miniscope-kick", daemon=True)
        self._miniscope_kicker.start()

    def _capture_loop(self) -> None:
        """Background thread for frame capture."""
        logger.debug("Capture loop started")
        try:
            self._capture_loop_inner()
        except Exception as e:
            logger.critical(f"Capture loop crashed: {e}", exc_info=True)
            self._state = CameraState.ERROR
            self._running = False
            self._notify_error(f"capture loop crashed: {e}")
        finally:
            self._release_orphaned_handles()
        logger.debug("Capture loop ended")

    def _release_orphaned_handles(self) -> None:
        """Release handles _release_handles parked while this loop was still reading."""
        with self._lock:
            handles, self._orphaned_handles = self._orphaned_handles, []
        for handle in handles:
            try:
                if hasattr(handle, "release"):
                    handle.release()
                else:
                    handle.close()  # picamera2
            except Exception:
                logger.debug("Releasing a parked camera handle failed", exc_info=True)

    #: A read slower than this is reported. Generous on purpose: the first
    #: frame after opening a device is legitimately slow, so the threshold is
    #: set where a camera can no longer keep up with any usable frame rate
    #: rather than where it is merely sluggish.
    _SLOW_READ_MS = 250.0

    #: With no frame for this long the camera is treated as gone (unplugged,
    #: driver hung): state goes to ERROR and on_error callbacks fire.
    _STALL_TIMEOUT_S = 5.0

    def _warn_if_slow(self, read_ms: float) -> None:
        """Say so when a camera delivers frames far slower than it was asked to.

        A camera that blocks for a second per frame opens cleanly, reports the
        right resolution and format, and then simply fails to stream -- which
        surfaces as "failed to retrieve frame" with nothing connecting it to
        the cause. The usual reason is exposure: auto-exposure in a dark arena
        runs the exposure time out to a second, and the frame rate is then its
        reciprocal. Naming that here turns a hardware mystery into a setting.
        """
        if read_ms < self._SLOW_READ_MS:
            return
        implied_fps = 1000.0 / read_ms if read_ms > 0 else 0.0
        logger.warning(
            f"Camera {self._settings.camera_index}: a frame took {read_ms:.0f} ms to "
            f"arrive (about {implied_fps:.1f} fps against the {self._settings.fps} fps "
            f"requested). The camera is delivering frames this slowly, so streaming "
            f"will stall. Check its exposure -- auto-exposure in a dark arena runs out "
            f"to a full second, and the frame rate follows it."
        )

    def _capture_loop_inner(self) -> None:
        """Inner capture loop - separated so top-level exceptions are always caught."""
        consecutive_failures = 0
        max_failures_before_log = 30  # Only log every 30 failures to avoid spam
        miniscope_check_interval = 30  # Check brightness every N frames
        miniscope_frame_count = 0
        self._target_frame_interval = 1.0 / max(self._settings.fps, 1)
        last_frame_time = 0.0
        last_ok = time.monotonic()

        while self._running:
            frame = None
            capture_ts = 0.0

            if (
                self._state == CameraState.STREAMING
                and time.monotonic() - last_ok > self._STALL_TIMEOUT_S
            ):
                self._state = CameraState.ERROR
                self._notify_error(
                    f"no frames for {self._STALL_TIMEOUT_S:.0f} s; camera disconnected?"
                )

            # Handle picamera2
            picam, cap = self._picamera2, self._capture  # locals: disconnect may park them
            if self._using_picamera2 and picam is not None:
                try:
                    frame = picam.capture_array()
                    capture_ts = time.time()
                    # picamera2 returns RGB, convert to BGR for OpenCV compatibility
                    if frame is not None:
                        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                except Exception as e:
                    consecutive_failures += 1
                    if (
                        consecutive_failures == 1
                        or consecutive_failures % max_failures_before_log == 0
                    ):
                        logger.warning(
                            f"Camera {self._settings.camera_index}: picamera2 capture failed: {e}"
                        )
                    time.sleep(0.01)
                    continue
            # Handle OpenCV capture
            elif cap is not None and cap.isOpened():
                # Use grab() + retrieve() which works better with V4L2 on Linux
                if not cap.grab():
                    consecutive_failures += 1
                    if (
                        consecutive_failures == 1
                        or consecutive_failures % max_failures_before_log == 0
                    ):
                        logger.warning(
                            f"Camera {self._settings.camera_index}: failed to grab "
                            f"frame (attempt {consecutive_failures})"
                        )
                    time.sleep(0.01)
                    continue
                # grab() returns once the frame is in: the closest we get to
                # its capture time. Taken before the throttle sleep below.
                capture_ts = time.time()

                ret, frame = cap.retrieve()
                if not ret or frame is None:
                    consecutive_failures += 1
                    if (
                        consecutive_failures == 1
                        or consecutive_failures % max_failures_before_log == 0
                    ):
                        logger.warning(
                            f"Camera {self._settings.camera_index}: failed to retrieve "
                            f"frame (attempt {consecutive_failures})"
                        )
                    time.sleep(0.01)
                    continue
            else:
                time.sleep(0.1)
                continue

            if frame is None:
                consecutive_failures += 1
                time.sleep(0.01)
                continue

            consecutive_failures = 0  # Reset on success
            last_ok = time.monotonic()
            if self._state == CameraState.ERROR:
                self._state = CameraState.STREAMING
                logger.info(f"Camera {self._settings.camera_index}: frames are arriving again")

            # Normalize frame format for grayscale cameras (Y800/GREY)
            # These cameras output 2D frames (height, width) instead of 3D (height, width, 3)
            # Convert to 3-channel BGR for consistency with the rest of the pipeline
            try:
                if len(frame.shape) == 2:
                    frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                elif len(frame.shape) == 3 and frame.shape[2] == 1:
                    frame = cv2.cvtColor(frame.squeeze(), cv2.COLOR_GRAY2BGR)
            except Exception as e:
                logger.warning(f"Frame conversion failed: {e}")
                continue

            # The negotiated size is what arrives, whatever was requested. Some
            # connect paths never read it back, and a recorder opened at the
            # requested size silently rejects every frame.
            size = (frame.shape[1], frame.shape[0])
            if size != tuple(self._settings.resolution):
                logger.warning(
                    f"Camera {self._settings.camera_index}: frames are {size[0]}x{size[1]}, "
                    f"not the configured {self._settings.resolution}; using the real size"
                )
                self._settings.resolution = size

            # Miniscope watchdog: kick LED if image goes dark (Linux only)
            # On Windows, LED is controlled via OpenCV properties, not v4l2-ctl
            # Not with the LED off: a dark image is then what was asked for, and
            # kicking it once a second only cost frames.
            if (
                self._settings.miniscope_mode
                and sys.platform != "win32"
                and self._settings.led_power > 0
            ):
                miniscope_frame_count += 1
                if miniscope_frame_count % miniscope_check_interval == 0:
                    mean_brightness = np.mean(frame)
                    if mean_brightness < 1.0:
                        self._kick_miniscope(mean_brightness)

            # Software FPS throttle - many USB cameras (especially miniscopes)
            # ignore cv2.CAP_PROP_FPS, so we enforce the target frame rate here
            now = time.time()
            elapsed_since_last = now - last_frame_time
            sleep_time = self._target_frame_interval - elapsed_since_last
            if sleep_time > 0.001 and not self._hardware_paced:
                time.sleep(sleep_time)

            last_frame_time = time.time()
            timestamp = capture_ts

            # Update FPS counter
            self._fps_counter += 1
            elapsed = timestamp - self._fps_timer
            if elapsed >= 1.0:
                self._current_fps = self._fps_counter / elapsed
                self._fps_counter = 0
                self._fps_timer = timestamp

            # Store last frame
            with self._lock:
                self._last_frame = frame.copy()
                self._last_timestamp = timestamp

            # Update queue (drop old frames if full)
            if self._frame_queue.full():
                try:
                    self._frame_queue.get_nowait()
                except Empty:
                    pass  # the consumer took it first
            self._frame_queue.put((frame, timestamp))

            # Notify callbacks (each gets its own copy so one callback
            # cannot mutate the frame seen by subsequent callbacks).  Snapshot
            # the list under the lock so registrations from the main thread
            # cannot mutate it mid-iteration.
            with self._lock:
                callbacks = list(self._frame_callbacks)
            for callback in callbacks:
                try:
                    callback(frame.copy(), timestamp)
                except Exception as e:
                    logger.error(f"Frame callback error: {e}")

        logger.debug("Capture loop ended")

    def capture_single_frame(self) -> np.ndarray | None:
        """
        Capture a single frame (blocking).

        Useful for taking snapshots without streaming.

        Returns:
            Frame as numpy array (BGR format), or None if capture failed
        """
        if self._capture is None or not self._capture.isOpened():
            return None

        ret, frame = self._capture.read()
        if not ret or frame is None:
            return None

        # Normalize grayscale frames to BGR for consistency
        if len(frame.shape) == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif len(frame.shape) == 3 and frame.shape[2] == 1:
            frame = cv2.cvtColor(frame.squeeze(), cv2.COLOR_GRAY2BGR)

        return frame

    def get_property(self, prop_id: int) -> float:
        """Get a camera property value."""
        if self._capture is None:
            return 0.0
        return self._capture.get(prop_id)

    def set_property(self, prop_id: int, value: float) -> bool:
        """Set a camera property value."""
        if self._capture is None:
            return False
        return self._capture.set(prop_id, value)

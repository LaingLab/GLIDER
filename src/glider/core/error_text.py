"""Turn an exception into a message a user can act on (LL-50).

Every error dialog should say what failed, why, and what to do next, and none
should show a bare ``str(e)``. :func:`describe_failure` builds that text from
a sentence naming the failed action and the exception. It recognises the
failures users meet most -- a serial port that is busy or missing, a camera
that will not open, FFmpeg not installed, a model file that is gone, an
optional extra that is not installed -- and gives a concrete next step for
each. Anything else is still wrapped in a sentence, never shown raw.

Kept free of Qt so it can be used from the core and tested headless.
"""

from __future__ import annotations

import errno
from pathlib import Path

# Import name -> the pip extra that installs it.
_EXTRAS: dict[str, str] = {
    "ultralytics": "vision",
    "lap": "vision",
    "onnxruntime": "pose-onnx",
    "sounddevice": "audio",
    "soundfile": "audio",
    "pydub": "audio",
    "mcp": "mcp",
    "adafruit_ads1x15": "i2c",
    "smbus2": "i2c",
    "spidev": "spi",
    "gpiozero": "rpi",
    "lgpio": "rpi",
    "umap": "behavior",
    "hdbscan": "behavior",
    "sklearn": "behavior",
    "lightgbm": "behavior",
    "matplotlib": "behavior",
    "yaml": "behavior",
}

_MODEL_SUFFIXES = {".pt", ".pth", ".onnx", ".engine", ".pkl", ".joblib", ".h5", ".ckpt"}

GENERIC_NEXT_STEP = "Try again. If it keeps failing, report it with this message."
WRITE_NEXT_STEP = (
    "Check the file is not open in another program (Excel locks CSV files) and "
    "the folder is writable, then try again."
)


def missing_extra_hint(module: str) -> str:
    """Return how to install the optional package that provides *module*."""
    top = module.split(".")[0]
    extra = _EXTRAS.get(top)
    if extra:
        return f'Install it with: pip install "glider[{extra}]", then restart GLIDER.'
    return f"Install it with: pip install {top}, then restart GLIDER."


def explain_error(exc: BaseException) -> tuple[str, str] | None:
    """Return ``(why, what_to_do)`` for a failure users commonly meet, else None."""
    text = str(exc)
    low = text.lower()

    if isinstance(exc, ModuleNotFoundError) and exc.name:
        return (
            f"The optional package '{exc.name}' is not installed.",
            missing_extra_hint(exc.name),
        )

    filename = str(getattr(exc, "filename", "") or "")
    if "ffmpeg" in filename.lower() or (isinstance(exc, FileNotFoundError) and "ffmpeg" in low):
        return (
            "FFmpeg is not installed, or is not on the PATH.",
            "Install FFmpeg (https://ffmpeg.org/download.html), make sure the "
            "ffmpeg command runs in a terminal, then restart GLIDER.",
        )

    # Serial ports: pyserial wraps the OS error in its message text.
    if "could not open port" in low or "serialexception" in type(exc).__name__.lower():
        if any(
            k in low
            for k in ("permissionerror", "access is denied", "resource busy", "lock", "in use")
        ):
            return (
                "The serial port is in use by another program.",
                "Close the Arduino IDE serial monitor, other GLIDER windows or any "
                "other program using the port, then connect again.",
            )
        if any(
            k in low for k in ("filenotfounderror", "cannot find", "no such file", "does not exist")
        ):
            return (
                "No device was found on that port.",
                "Check the USB cable, then pick the right port in the Hardware panel "
                "(the port name can change after replugging).",
            )
    if "telemetrix connection timed out" in low or "failed to connect to arduino" in low:
        return (
            "The board did not answer.",
            "Check the USB cable and the port in the Hardware panel, and that the "
            "Arduino runs the Telemetrix4Arduino sketch. Then connect again.",
        )

    if "camera" in low and any(
        k in low for k in ("could not open", "failed to open", "cannot open")
    ):
        return (
            "The camera could not be opened.",
            "Check it is plugged in and that no other program (Zoom, OBS, another "
            "GLIDER window) is using it, then pick it again in Camera Settings.",
        )

    if isinstance(exc, FileNotFoundError):
        name = filename or text
        if Path(filename).suffix.lower() in _MODEL_SUFFIXES:
            return (
                f"The model file {Path(filename).name} is missing.",
                "Pick the model again, or check the drive it is on is connected.",
            )
        return (
            f"{name} was not found." if filename else "A file it needs was not found.",
            "Check the file still exists and the drive it is on is connected.",
        )
    if isinstance(exc, PermissionError):
        return (
            (
                f"GLIDER is not allowed to use {filename}."
                if filename
                else f"GLIDER was refused access: {text.rstrip('.')}."
            ),
            "Close any program that has it open, or choose a folder you can write to.",
        )
    if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
        return ("The disk is full.", "Free some space, then try again.")
    return None


def short_reason(exc: BaseException) -> str:
    """One-paragraph reason for *exc*: the known why and fix, else its own text.

    For places that pass a reason on as a string (worker signals, lists of
    failures) and so cannot hand the exception itself to
    :func:`describe_failure`.
    """
    known = explain_error(exc)
    if known is not None:
        return f"{known[0]} {known[1]}"
    return str(exc).strip() or type(exc).__name__


def describe_failure(
    what: str,
    exc: BaseException | str | None = None,
    *,
    next_step: str | None = None,
) -> str:
    """Build a dialog message: what failed, why, and what to do next.

    Args:
        what: The failed action as a sentence, e.g. "Could not connect to arduino_1".
        exc: The exception (or a reason already worded for users), if any.
        next_step: What the user should do, when the caller knows better
            than the generic advice. A recognised error's own advice wins.
    """
    what = what.rstrip(".")
    why = None
    todo = next_step
    if isinstance(exc, BaseException):
        known = explain_error(exc)
        if known is not None:
            why, todo = known
        else:
            detail = str(exc).strip() or type(exc).__name__
            why = f"The error was: {detail.rstrip('.')}."
    elif exc:
        why = exc.strip()
        if why[-1:] not in ".!?":
            why += "."
    parts = [f"{what}."]
    if why:
        parts.append(why)
    parts.append(todo or GENERIC_NEXT_STEP)
    return "\n\n".join(parts)


CONNECT_NEXT_STEP = "Check the USB cable and the port in the Hardware panel, then connect again."


def describe_connect_failures(failures: dict[str, BaseException | None]) -> str:
    """Message for one or more boards that would not connect.

    Args:
        failures: board id -> the error it reported (None when it gave none).
    """
    if len(failures) == 1:
        ((board_id, exc),) = failures.items()
        return describe_failure(
            f"Could not connect to {board_id}", exc, next_step=CONNECT_NEXT_STEP
        )
    lines = [f"Could not connect to {len(failures)} boards: {', '.join(failures)}."]
    steps: list[str] = []
    for board_id, exc in failures.items():
        known = explain_error(exc) if exc is not None else None
        if known is not None:
            lines.append(f"{board_id}: {known[0]}")
            if known[1] not in steps:
                steps.append(known[1])
        elif exc is not None:
            lines.append(f"{board_id}: the error was: {str(exc).strip() or type(exc).__name__}")
        else:
            lines.append(f"{board_id}: the board did not answer.")
    if not steps:
        steps.append(CONNECT_NEXT_STEP)
    return "\n".join(lines) + "\n\n" + "\n".join(steps)

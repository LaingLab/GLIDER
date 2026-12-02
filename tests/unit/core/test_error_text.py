"""Error messages say what failed, why, and what to do next (LL-50)."""

import errno

from glider.core.error_text import (
    GENERIC_NEXT_STEP,
    describe_connect_failures,
    describe_failure,
    explain_error,
    short_reason,
)


class SerialException(OSError):  # noqa: N818 - mirrors pyserial's name
    """Stand-in for serial.SerialException, matched by name and message."""


def test_port_busy_is_recognised():
    exc = SerialException(
        "could not open port 'COM3': PermissionError(13, 'Access is denied.', None, 5)"
    )
    why, todo = explain_error(exc)
    assert "in use by another program" in why
    assert "serial monitor" in todo


def test_missing_port_is_recognised():
    exc = SerialException(
        "could not open port 'COM9': FileNotFoundError(2, 'The system cannot find the file "
        "specified.', None, 2)"
    )
    why, todo = explain_error(exc)
    assert "No device was found" in why
    assert "USB cable" in todo


def test_board_timeout_names_the_sketch():
    why, todo = explain_error(RuntimeError("Telemetrix connection timed out"))
    assert "did not answer" in why
    assert "Telemetrix4Arduino" in todo


def test_ffmpeg_missing():
    exc = FileNotFoundError(errno.ENOENT, "No such file or directory", "ffmpeg")
    why, todo = explain_error(exc)
    assert "FFmpeg is not installed" in why
    assert "ffmpeg.org" in todo


def test_model_file_missing():
    exc = FileNotFoundError(errno.ENOENT, "No such file or directory", "C:/models/pose.pt")
    why, _ = explain_error(exc)
    assert why == "The model file pose.pt is missing."


def test_missing_extra_names_the_pip_extra():
    exc = ModuleNotFoundError("No module named 'ultralytics'", name="ultralytics")
    why, todo = explain_error(exc)
    assert "'ultralytics' is not installed" in why
    assert 'pip install "glider[vision]"' in todo


def test_camera_will_not_open():
    why, todo = explain_error(RuntimeError("Could not open camera 0"))
    assert "camera could not be opened" in why
    assert "Camera Settings" in todo


def test_disk_full():
    assert explain_error(OSError(errno.ENOSPC, "No space left on device")) == (
        "The disk is full.",
        "Free some space, then try again.",
    )


def test_unknown_error_is_wrapped_not_bare():
    text = describe_failure("Could not save the experiment", ValueError("bad zone"))
    assert text.startswith("Could not save the experiment.\n\n")
    assert "The error was: bad zone." in text
    assert text.endswith(GENERIC_NEXT_STEP)


def test_caller_next_step_used_for_unknown_errors():
    text = describe_failure("Could not x", KeyError("k"), next_step="Do y.")
    assert text.endswith("Do y.")


def test_known_error_advice_wins_over_caller_step():
    exc = FileNotFoundError(errno.ENOENT, "No such file or directory", "ffmpeg")
    text = describe_failure("Recording could not start", exc, next_step="Do y.")
    assert "Install FFmpeg" in text
    assert "Do y." not in text


def test_string_reason_gets_a_full_stop():
    text = describe_failure("Install failed.", "pip exited with code 1", next_step="Retry.")
    assert text == "Install failed.\n\npip exited with code 1.\n\nRetry."


def test_short_reason():
    assert short_reason(ValueError("plain")) == "plain"
    assert short_reason(RuntimeError("Telemetrix connection timed out")).startswith(
        "The board did not answer."
    )


def test_connect_failures_single_and_many():
    one = describe_connect_failures({"arduino": None})
    assert one.startswith("Could not connect to arduino.")
    assert "USB cable" in one

    many = describe_connect_failures(
        {
            "a": SerialException("could not open port 'COM3': PermissionError(13)"),
            "b": None,
        }
    )
    assert many.startswith("Could not connect to 2 boards: a, b.")
    assert "a: The serial port is in use by another program." in many
    assert "b: the board did not answer." in many


def test_permission_error_without_a_filename_keeps_its_text():
    why, _ = explain_error(PermissionError("denied"))
    assert why == "GLIDER was refused access: denied."

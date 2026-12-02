"""The no-hardware demo: an experiment anyone can run in a few minutes.

GLIDER is hard to evaluate without a rig. This module describes one small
experiment that needs nothing plugged in:

* the **camera** is a recording, :data:`DEMO_VIDEO_NAME`, played through the
  live path by the existing rehearsal mechanism (:mod:`glider.vision.video_pump`);
* the **tracker** is background subtraction (MOG2), which needs no GPU and no
  model download;
* the **board** is :class:`~glider.hal.mock_board.MockBoard`, registered as the
  ``"mock"`` driver, and the **stimulus** is a digital output on it -- an LED
  that nothing physical is wired to, but whose every write lands in the event
  log exactly as a real one would;
* the **flow** is a Zone Input node: entering the zone turns the LED on and
  leaving turns it off.

**The video is synthetic.** It is rendered by ``tools/make_demo_video.py`` (a
dark ellipse wandering a noisy floor), so it has no rights to clear and no
animal behind it. The zone below is where that script steers the "animal", so
the two must change together; ``test_demo.py`` checks they still agree.

Qt-free on purpose: the window decides *where* the files go and *when* to run;
this module only says *what* the experiment is.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from glider.vision.cv_processor import CVSettings

__all__ = [
    "DEMO_EXPERIMENT_NAME",
    "DEMO_FILE_NAME",
    "DEMO_VIDEO_NAME",
    "LED_DEVICE_ID",
    "LED_PIN",
    "adopt_demo_video",
    "ZONE_ID",
    "ZONE_NAME",
    "ZONE_RECT",
    "demo_session_dict",
    "demo_video_path",
    "write_demo_experiment",
]

#: The bundled clip, under ``glider/assets``.
DEMO_VIDEO_NAME = "demo_arena.mp4"

#: What the demo experiment is saved as, and called.
DEMO_FILE_NAME = "GLIDER demo.glider"
DEMO_EXPERIMENT_NAME = "GLIDER demo"

#: The zone the animal visits, in normalized ``(x, y)`` frame coordinates:
#: top-left then bottom-right, as :class:`~glider.vision.zones.Zone` stores a
#: rectangle. ``tools/make_demo_video.py`` paints it on the floor and steers
#: the animal through it.
ZONE_ID = "demo_zone"
ZONE_NAME = "Stimulus zone"
ZONE_RECT: tuple[tuple[float, float], tuple[float, float]] = ((0.60, 0.25), (0.88, 0.75))

#: The simulated stimulus: a digital output on the mock board.
BOARD_ID = "sim"
LED_DEVICE_ID = "led"
LED_PIN = 13


def demo_video_path() -> Path:
    """Where the bundled demo clip is installed.

    Resolved from the package, so it is right in a source checkout, a wheel and
    a frozen build alike. The file may be missing from a build that dropped
    package data; callers check, and say so, rather than assume.
    """
    return Path(__file__).resolve().parent / "assets" / DEMO_VIDEO_NAME


def _vision_settings() -> dict[str, Any]:
    """Background subtraction tuned for the demo clip, as a ``vision`` block."""
    settings = CVSettings()
    # The defaults already pick background subtraction; spelled out so the
    # demo does not change meaning if the default ever does.
    from glider.vision.cv_processor import DetectionBackend

    settings.backend = DetectionBackend.BACKGROUND_SUBTRACTION
    settings.enabled = True
    settings.draw_overlays = True
    return settings.to_dict()


def demo_session_dict(recording_directory: str | Path = "") -> dict[str, Any]:
    """The demo experiment, in the ``.glider`` session format.

    Args:
        recording_directory: Where its runs are written. Empty uses GLIDER's
            default data folder, as any experiment without one does.
    """
    x1, y1 = ZONE_RECT[0]
    x2, y2 = ZONE_RECT[1]
    zone_node = "zone_input_demo"
    led_on = "output_led_on"
    led_off = "output_led_off"
    return {
        "metadata": {
            "name": DEMO_EXPERIMENT_NAME,
            "description": (
                "Runs with no hardware: a synthetic arena video stands in for the "
                "camera, background subtraction tracks the animal, and a simulated "
                "LED turns on while it is in the stimulus zone."
            ),
            "recording_directory": str(recording_directory or ""),
        },
        "hardware": {
            "boards": [
                {
                    "id": BOARD_ID,
                    "driver_type": "mock",
                    "port": None,
                    "board_type": "mock",
                    "auto_reconnect": False,
                    "settings": {},
                }
            ],
            "devices": [
                {
                    "id": LED_DEVICE_ID,
                    "device_type": "DigitalOutput",
                    "name": "LED (simulated)",
                    "board_id": BOARD_ID,
                    "pins": {"output": LED_PIN},
                    "settings": {},
                }
            ],
        },
        "flow": {
            "nodes": [
                {
                    "id": zone_node,
                    "node_type": "ZoneInput",
                    "position": [-420.0, -60.0],
                    "state": {"zone_id": ZONE_ID, "zone_name": ZONE_NAME},
                    "device_id": None,
                    "visible_in_runner": True,
                },
                {
                    "id": led_on,
                    "node_type": "Output",
                    "position": [-60.0, -140.0],
                    "state": {"value": 1},
                    "device_id": LED_DEVICE_ID,
                    "visible_in_runner": False,
                },
                {
                    "id": led_off,
                    "node_type": "Output",
                    "position": [-60.0, 40.0],
                    "state": {"value": 0},
                    "device_id": LED_DEVICE_ID,
                    "visible_in_runner": False,
                },
            ],
            "connections": [
                {
                    "id": "conn_enter_led_on",
                    "from_node": zone_node,
                    "from_output": 2,  # On Enter
                    "to_node": led_on,
                    "to_input": 0,
                    "connection_type": "exec",
                },
                {
                    "id": "conn_exit_led_off",
                    "from_node": zone_node,
                    "from_output": 3,  # On Exit
                    "to_node": led_off,
                    "to_input": 0,
                    "connection_type": "exec",
                },
            ],
        },
        "zones": {
            "zones": [
                {
                    "id": ZONE_ID,
                    "name": ZONE_NAME,
                    "shape": "rectangle",
                    "vertices": [[x1, y1], [x2, y2]],
                    "color": [0, 200, 255],
                }
            ],
            "config_width": 640,
            "config_height": 480,
        },
        "vision": _vision_settings(),
    }


def write_demo_experiment(folder: Path, recording_directory: str | Path = "") -> Path:
    """Write the demo experiment into ``folder`` and return its path.

    Rewritten every time, so a demo someone has edited and saved over is put
    back the way it ships the next time they ask for the demo.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / DEMO_FILE_NAME
    data = demo_session_dict(recording_directory)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def adopt_demo_video(folder: Path, video: Path | None = None) -> Path | None:
    """Copy the clip into a demo run's folder, named as its camera video would be.

    A run fed by a rehearsal has no camera, so it records no video, and Session
    Review would show its tracking over a blank frame. The clip *is* what the
    "camera" saw, frame for frame (the pump never skips one, and a frame the
    CV queue drops is still logged, empty), so it goes beside the tracking CSV under the recording's own name -- ``<base>.mp4``
    for ``<base>_tracking.csv`` -- which is how review pairs a video with its
    run. Returns the copy, or None when the folder holds no tracking to pair
    it with.
    """
    folder = Path(folder)
    tracking = sorted(folder.glob("*_tracking.csv"))
    if not tracking:
        return None
    base = tracking[-1].name[: -len("_tracking.csv")]
    target = folder / f"{base}.mp4"
    if not target.exists():
        shutil.copyfile(video or demo_video_path(), target)
    return target

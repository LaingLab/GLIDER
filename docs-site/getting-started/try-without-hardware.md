# Try GLIDER Without Hardware

You don't need a board, a camera or a trained model to see what GLIDER does.
The **demo** runs a small closed-loop experiment start to finish on simulated
devices:

1. An arena video stands in for the camera.
2. GLIDER tracks the animal with **background subtraction**. That needs no GPU
   and nothing to download.
3. When the animal enters the **stimulus zone**, a simulated **LED** turns on.
   It turns off again when the animal leaves.
4. When the video ends, the run stops and opens in **Session Review**.

The whole run takes about 20 seconds.

## Run the demo

1. [Install GLIDER](installation.md) and launch it.
2. On the start screen, click **Try the Demo — no hardware needed**.

GLIDER opens the demo experiment and switches to the **Dashboard**, then
starts playing the video. While it plays:

- the camera view shows the tracked animal (a green box) and the stimulus zone
  (yellow);
- the status bar shows the run as **RUNNING**, and the camera panel says a
  rehearsal is playing.

When the video ends, the run stops and **Session Review** opens on it. You'll
see the video, the tracking, and the LED's on/off events on the timeline, one
pulse for each visit to the zone. Scrub the timeline to check that each pulse
starts when the animal crosses into the zone.

!!! note "Session Review needs the behavior extra"
    Session Review comes with the `behavior` extra
    (`install.ps1 -Extra behavior`, or `pip install "glider[behavior]"`).
    Without it the demo still runs, then tells you which folder the run was
    saved in.

## What's in the demo

Open the **Experiment** and **Dashboard** tabs to see how it is built. It's an
ordinary experiment, so you can edit it, save a copy, and build on it.

| Part | In the demo | On a real rig |
|---|---|---|
| Board | **Simulated board** (driver `mock`). Every write is logged; nothing is driven. | An Arduino, a Raspberry Pi or a Bluetooth device |
| Stimulus | **LED (simulated)**, a Digital Output on pin 13 | Your LED, laser driver, valve… |
| Camera | The bundled clip, played by [rehearsal](../camera-behavior/rehearsal.md) | A USB or Pi camera |
| Tracking | Background subtraction | Background subtraction, YOLO or a pose model |
| Logic | **Zone Input** → *On Enter* → **Output** (1); *On Exit* → **Output** (0) | The same |

Each demo run is saved, like any run, in its own numbered folder under
`Documents/GLIDER/Demo/runs/`. The folder holds the device event log (the LED
writes), the tracking CSV, the timing log and a copy of the clip. The demo
experiment itself is `Documents/GLIDER/Demo/GLIDER demo.glider`. GLIDER writes
it again each time you click **Try the Demo**, so the demo always starts from
the version that ships.

## The video is synthetic

The clip is **not real footage**. A script (`tools/make_demo_video.py` in the
repository) draws a dark ellipse moving along a smooth random path across a
lightly textured floor, passing through the marked zone three times. It is
640×480 at 30 fps and 20 seconds long. It exists so the demo has something to
track without needing animal footage that someone would have to clear for
sharing. Real tracking is harder: lighting changes, bedding, reflections and
an animal that stops moving all make it more difficult.

### Using your own footage

Use the same experiment with a real recording:

1. Open the demo experiment. In the camera panel, set **Source** to
   **Video file** and click **Browse…** to load your recording (see
   [Camera & Recording](../camera-behavior/camera.md)).
2. Redraw the [zone](../camera-behavior/camera.md#zones-regions-of-interest)
   over your arena. The demo's zone fits the synthetic clip, not your
   footage.
3. Click **Rehearse**. The run records exactly as the demo's does.

If the animal sits still for a long time, background subtraction gradually
treats it as part of the background. For footage like that, use a
[pose model](../camera-behavior/pose-models.md) or YOLO tracking
(see [Tracking](../camera-behavior/tracking.md)).

## Next steps

- [Your First Experiment](first-experiment.md): build a graph yourself.
- [Closed-loop Rehearsal](../camera-behavior/rehearsal.md): the mechanism the demo uses.
- [Devices & Hardware](../building/devices.md): swap the simulated board for a real one.

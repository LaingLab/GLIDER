# glider-spinnaker

Teledyne FLIR machine-vision cameras for GLIDER: the Blackfly S and any other camera
the Spinnaker SDK sees (USB3 Vision and GigE Vision).

These cameras are not webcams, so GLIDER's own camera search (DirectShow, V4L2) never
finds them. With this plugin each one appears in the camera list as its model and
serial number, for example *Blackfly S BFS-U3-51S5M (26204334)*, and previews,
records, tracks and joins Multi-Camera Recording like any other camera.

## Install

1. **Spinnaker SDK.** Install it from Teledyne's Spinnaker download page (needs a free
   account). It brings the USB3 Vision driver; check the camera opens in SpinView.
2. **PySpin.** From the same page, download the *Spinnaker Python* package for your
   Spinnaker version and GLIDER's Python (3.12, 64-bit), for example
   `spinnaker_python-4.4.0.246-cp312-cp312-win_amd64.zip`. Unzip it and install the
   wheel into GLIDER's environment:

   ```
   uv pip install --no-deps path\to\spinnaker_python-4.4.0.246-cp312-cp312-win_amd64.whl
   ```

   It is not on PyPI, so this plugin cannot install it for you. It needs numpy 2.
3. **This plugin**, from the GLIDER checkout, into the same environment:

   ```
   uv pip install -e plugins/glider-spinnaker
   ```

Restart GLIDER and press the camera list's refresh button. Without PySpin the plugin
offers no cameras and logs why; GLIDER otherwise works as before.

## How the settings apply

* **Resolution.** The camera keeps its whole field of view. A requested size smaller
  than the sensor is reached with 2× or 4× binning (the largest that still gives at
  least the size asked for, and no more than the camera supports); otherwise you get
  the full sensor. GLIDER shows and records the size the camera delivers. The
  2448×2048 BFS-U3-51S5M bins up to 2× only, so any size up to 1224×1024 (640×480,
  320×240) gives 1224×1024. Its binning sums pixels by default, so a binned image is
  brighter than a full-resolution one at the same exposure.
* **Frame rate** is set on the camera (`AcquisitionFrameRate`), clamped to what the
  camera allows at that size and exposure. GLIDER's software frame throttle is off for
  these cameras, since it only dropped frames against the camera's own clock.
* **Exposure.** *Auto* runs the camera's continuous auto-exposure. Otherwise the slider
  value is log2 of the exposure in seconds, as for webcams: -5 is 1/32 s (31 ms), -8 is
  1/256 s (3.9 ms). An exposure longer than the frame period lowers the frame rate;
  GLIDER warns when that happens.
* **Gain** is left on the camera's auto-gain. Brightness, contrast, saturation and
  focus are webcam controls these cameras do not have.
* **Pixel format.** Mono8 on mono cameras; BGR8 or the camera's Bayer format
  (converted to colour) on colour cameras.
* Frames are taken newest-first: if GLIDER falls behind, old frames are dropped rather
  than queued, as for webcams.

## Camera numbers

GLIDER addresses cameras by number. Spinnaker cameras are numbered from 1000 in
serial-number order, so a saved experiment reopens the same camera as long as the
same set of Spinnaker cameras is plugged in.

## Tests

```
pytest plugins/glider-spinnaker/tests
```

The tests use a stand-in for PySpin and need neither the SDK nor a camera.

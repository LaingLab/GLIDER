# Changelog

All notable changes to GLIDER are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Teledyne FLIR Blackfly S (Spinnaker) cameras, through the new
  `glider-spinnaker` plugin.** Machine-vision cameras are not webcams, so GLIDER
  never listed them. With the plugin and Teledyne's PySpin wheel installed, each
  Spinnaker camera appears in the camera list as its model and serial number,
  and previews, records and joins Multi-Camera Recording like any other camera.
  The frame rate is set on the camera itself, and a requested size below the
  sensor's is reached by binning, which keeps the whole field of view. Exposure
  and gain follow the settings dialog. Core GLIDER gains a camera-backend hook
  (`glider.camera_backend` entry points) for this; it carries no vendor SDK.
  (LL-115)

- **Try GLIDER without hardware.** The start screen has a new **Try the Demo**
  button. It opens a small experiment on a simulated board and plays a bundled
  arena video through the rehearsal path. Background subtraction tracks the
  animal (no GPU, nothing to download), a simulated LED turns on while the
  animal is in the stimulus zone, and when the video ends the run opens in
  Session Review. The clip is synthetic: `tools/make_demo_video.py` renders it.
  The simulated board is now a registered driver (`mock`), so an experiment
  saved with it opens again. A rehearsal now also writes the tracking CSV when
  no camera is connected. See *Getting Started → Try Without Hardware*.

- **Pick cameras, and record them one at a time, in Multi-Camera Recording.**
  Each row of the status table now has a checkbox and its own **Record** /
  **Stop** button. Unticking a camera disconnects it, which frees its USB
  bandwidth, so it is neither previewed nor recorded. The choice is remembered
  in `~/.glider/camera_selection.json`, and the camera panel's Multi-Camera mode
  leaves those cameras out too, so an experiment does not record them. A row's
  button starts or stops that camera alone and leaves the others as they are.
  Each camera shows its own take time, and its file is finished in the
  background so the other previews keep running. **Record All** adds any
  cameras not yet recording to the run that is going, and **Stop All** stops
  every camera. A camera restarted within the same second gets a `_take2` file
  instead of overwriting the first, and cameras are listed in number order
  (cam_2 before cam_10). The preview tiles now show each camera's frame rate
  instead of "-- FPS".

- **Pup retrieval scoring.** A **Pup Retrieval** protocol (picked in the
  Experiment form's **Protocol** dropdown, by the Run tab's built-in Pup
  Retrieval preset, or in Session Review's new **Protocol** selector, one value
  shared by all three) switches on the scoring described below; every other
  experiment sees none of it. The Experiment form's Protocol box is now that
  dropdown, with the old Type box merged into it; the free-text protocol it used
  to hold stays in saved files and recording headers but is no longer shown.
  Protocols are a table of presets, each listing the analyses it unlocks, so a
  future analysis (Open Field, say) is one new entry. The Run tab's preset menu
  ships two built-in presets, **Pup Retrieval** (Dam ID, Postnatal day, Litter
  size) and **Open Field** (Animal ID, Group), which set the open experiment's
  protocol and run fields and leave its flow and devices alone. Under Pup
  Retrieval the Batch Pose window can also run a semantic pup segmentation model
  and track every pup through each video (`<video>_pups.npz`). Session Review
  opens a bare video (Open video…, for any protocol) or a folder of them as a
  cohort, and under Pup Retrieval a new Retrieval tab sets the nest (redrawn from
  the playhead when the dam moves it), the trial start and the scale, then scores
  each pup's contact and retrieval latency, carries and drops against cohort-wide
  thresholds (**Thresholds…**, saved as `retrieval_protocol.json`; default cutoff
  5 min). Pups,
  the nest and the dam's nose are drawn on the video; the timeline gets a state
  lane for each pup and one for the nose's distance to the nest; and pups
  retrieved, dam in nest and nose-to-nest distance join the epoch table and range
  CSV. `retrieval.csv`, `retrieval_litter.csv` and per-frame `_nest_distance.csv`
  export the cohort.
- **One command installs GLIDER from source**, and running it again updates it:
  `install.sh` on macOS, Linux and the Raspberry Pi, `install.ps1` on Windows.
  It installs uv and git when they are missing, puts GLIDER in `~/glider` (or
  `GLIDER_DIR`), and installs the platform's extras plus any `--extra` you pass.
- **`glider doctor` checks that this machine can run GLIDER**: the Python
  version, the venv, Qt and the core libraries, each optional extra, FFmpeg and
  the inference device, each problem with the command that fixes it. An extra
  you never installed is noted, not failed. It replaces `--check-deps`, which
  still works. The by-hand Pi steps are fixed too: `uv sync` replaced their
  system-Python venv, so apt's PyQt6 vanished.

- **GLIDER picks up changes to the open experiment made outside it**, such as
  an agent's edits through `glider-mcp`: it reloads when there are no unsaved
  edits, and otherwise offers Reload / Keep mine. Changes during a run wait
  until the run ends.
- **AI agents can design experiments and analyze recordings** through a new
  MCP server, `glider-mcp` (`uv sync --extra pc --extra mcp`). Agents list node and
  device types, build `.glider` files that are validated by GLIDER's own
  loader before they are written, and summarize, tabulate and plot recordings.
  The server never connects hardware or runs an experiment. Node and device
  settings are published and checked, the validator names misplaced or misspelled
  fields, and `session_summary` reports time in each behavioural state.
- **Session Review is rebuilt as an editor**, laid out like DaVinci Resolve's
  Edit page: the loaded **sessions** down the left, grouped by treatment, each
  row badged with the video, poses and hardware it has; the **viewer** in the
  middle, with a HUD naming the behaviour under the playhead and every output
  the rig is driving; an **inspector** on the right that fills with the
  selected range's numbers as soon as a drag ends; and a full-width
  **timeline** below, behaviour and hardware as tracks under one playhead, with
  a **navigator** above it that always shows the whole session.
  - **A live recording folder opens without an ethogram.** Its labels are the
    rig's `behavioral_state` and its position the tracked centroid.
  - **Opening a folder as a cohort groups it by `glider_project.json`.** A
    manifest that cannot be read loads the sessions ungrouped, with a warning.
  - **New keys:** I and O set the range's In and Out at the playhead; X selects
    the bout under it; Z zooms to the range and ⇧Z fits the session; J, K and L
    shuttle back, stop and forward (again for 2×, 4×, 8×); Esc clears the
    range; ⌘A (Ctrl+A elsewhere) selects the whole session.
  - **Markers.** M drops a point marker at the playhead ("door stuck here");
    ⇧M keeps the In/Out range as a named range marker. Double-click one to
    name it, colour it, add a note, or share it with the **whole cohort**;
    drag it to move it; ↑ and ↓ step between them. They are saved beside the
    data (`review_markers.json`, and `cohort_markers.json` in a folder opened
    as a cohort), never over a file that could not be read.
  - **An epoch table** replaces the Cohort tab: every session against the
    cohort's range markers (Baseline, Stim, Post) and the current range,
    with a mean and SEM per group, exportable tidy or wide.

- **A splash screen, a landing page, and top-level tabs.** GLIDER used to open
  straight onto an empty node graph belonging to an unnamed, unsaved session,
  with no sign it was still starting up.
  - The **splash** shows the logo while plugin discovery, hardware enumeration
    and the vision imports run. Its five seconds are a *floor*, not a duration:
    initialisation that runs longer keeps it up, and the main window is not
    shown until it hands over, so the window never appears before the logo it
    was meant to be hiding behind.
  - The **landing page** offers New Experiment, Open Experiment… and a recent
    list (pruned on read, so an entry that no longer resolves is not offered).
    Skipped when `--file` named something, and on the Pi, which is a kiosk
    beside a rig and opens on the run.
  - Four **tabs**, centred: **Experiment**, **Dashboard**, **Run**, **Analyze**.
    New and Open land on Experiment, because naming the experiment and entering
    its animals comes before wiring anything up.
- **Experiment setup is a page, not four modal dialogs.** Experiment Settings,
  Zone Configuration and Lab Setup were modals you had to know the name of to
  find, and no two could be open at once. They are now sections of the
  **Experiment** tab — **Metadata**, **Mice**, **Zones**, **Lab Vocabulary** and
  **Plugins** — each still the same editor, embedded rather than rewritten.
  Metadata and Mice are backed by one editor underneath, so a subject added on
  one and a protocol typed on the other reach the session through a single
  object. The dialogs still work as dialogs for every other caller.
- **An Analyze tab.** Behavior Analysis, Batch Pose Tracking, Session Review,
  Multi-Camera Recording and the device check each get a card. They stay
  windows — each wants a whole screen — so the cards are front doors; what was
  missing was never the window, it was any sign that the window existed. A card
  can also do what a greyed menu item could not: for the three tools that need
  an optional dependency stack, it prints the exact install line.
- **The experiment name, run state and board dots are on every tab.** The status
  strip moved out of the Builder frame and onto the window, which also means it
  finally reports in runner mode, where there is no Builder frame and every
  refresh used to be dropped. The tabs are centred on the *window* by overlay
  rather than by a stretch, so the group does not slide sideways when the
  experiment name changes length.
- **Section and tool icons**, drawn from the vendored [Lucide](https://lucide.dev)
  set (ISC, in `gui/styles/icons/lucide/` with its licence) and recoloured to a
  pastel per section. The colour is identity rather than state: an icon keeps
  its hue when its row is selected, because an icon that changed colour on
  selection would throw away the thing that made it findable.

- **BLE peripherals report their own connection state**, separately from the
  host adapter's. A peripheral that goes out of range, loses power, or is
  claimed by another central shows **Disconnected** in the Hardware panel and
  gets its own dot on the status strip, beside the boards. GLIDER reconnects it
  on its own with bounded backoff — 5, 10, 20, 40 and 60 seconds, up to twelve
  attempts — before giving up into **Error**. A run is not paused while this
  happens; a warning notification says so and names whether GLIDER is still
  retrying or has stopped.
- **A Maimu writes `off` when a dropped link comes back.** Its firmware runs a
  pulse train on its own, so a link that died mid-train left it stimulating
  with nothing attached to stop it; the reconnect now puts it in a known state
  before anything else touches the device.
- **Devices can declare an action's arguments** (`ACTION_ARGS_SCHEMA`),
  rendered as labelled number fields beside the action's button in both the
  Builder's Device Control panel and the Runner's manual controls. This is
  what makes Maimu's `pulse` — a period and a duration — pressable from
  either.
- **Plugins can teach GLIDER to read a new pose format.** A plugin that
  registers a `POSE_CONVERTERS` table (entry point group `glider.pose`) is
  asked about every model folder a researcher selects, and converts the ones it
  recognises into the ONNX + `glider_pose.json` pair GLIDER runs. The division
  is that core runs ONNX and plugins turn a vendor's folder into it, which is
  what lets each vendor's framework stay out of GLIDER's dependency tree.
- **DeepLabCut models load, through the new `glider-dlc` plugin.** Select the
  folder DeepLabCut wrote — `pytorch_config.yaml` beside a `snapshot-*.pt`, or
  the project above it — and GLIDER converts it once and runs it. DeepLabCut
  3.x, single animal; a 2.x (TensorFlow) folder is recognised and says so
  rather than reporting a missing config, and a multi-animal head is named
  rather than converted wrongly.
  - The plugin itself has **no dependencies**. DeepLabCut is needed to read a
    snapshot at all — a checkpoint is a bare PyTorch `state_dict` — but it
    brings about 1.3 GB with it, so instead of carrying that, the first
    conversion builds a private Python 3.12 environment under
    `~/.glider/envs/deeplabcut` with `uv` and converts in there. The dialog
    says so, with the size, before anything is downloaded. Set
    `GLIDER_DLC_ENV` to an existing DeepLabCut virtualenv and nothing is.
  - The output stride is **measured from the network** rather than read from
    its config: it is the backbone's stride divided by whatever the head's
    deconvolutions undo, and a ResNet-50 and an HRNet-w32 trained on the same
    data differ by a factor of four. Measured from two input sizes, not one,
    because every DeepLabCut head adds a cell past the edge — a single ratio
    reads a stride-8 ResNet as 7.53 at 128 px and 7.88 at 512 px. Verified
    against DeepLabCut 3.0.1 for both backbone families, matching its own
    inference to within 3.1e-06.
- **`glider-maimu`, `glider-sleap` and `glider-dlc` can be released to PyPI**,
  each by its own workflow using Trusted Publishing, exactly as `glider-harp`
  already is — no API token exists anywhere. Tag `<dist>-v<version>` to
  publish; a tag that disagrees with the declared version fails before the
  build, because PyPI never lets a version be re-uploaded.
  - Each release also checks its wheel *registers*: the entry-point group and
    name are asserted against the built artifact. That is the one failure that
    is otherwise invisible — a plugin registered under the wrong name loads
    without error and does nothing, which is how `glider-maimu` shipped once.
  - Three near-identical workflow files rather than one shared one, on
    purpose: PyPI matches its trusted publisher against the workflow that
    requests the token and does not support reusable workflows
    (warehouse#11096), so factoring the body out would stop publishing working.
- **The Plugins window lists all four in-repo plugins.** `glider-maimu` was
  installable but absent from the bundled catalogue, so it did not appear
  there at all; `glider-sleap` and `glider-dlc` join it. The catalogue is what
  the window reads, so an entry is what makes a plugin visible and described
  rather than something you have to already know about.
- **A converter can say what a conversion will cost before it starts**
  (`preflight`), shown above the question in the confirmation dialog. Optional,
  and deliberately not part of the converter Protocol, so adding it cannot make
  an existing converter stop satisfying the check. It is what keeps a
  multi-gigabyte first run from starting silently behind a wait cursor.
- **YOLO pose tracking can follow more than one animal through a video.**
  Batch inference used to write one track per video no matter how many
  animals were in frame — GLIDER's pose container held one animal and there
  was nowhere to put a second. Set **Animals** in the Batch Pose Tracking
  window and it now stitches ByteTrack's fragments, which fork into a fresh id
  every time two animals cross or occlude, into exactly that many lifelong
  tracks. DeepLabCut and SLEAP are single-instance architectures, so
  multi-animal tracking has nowhere to put a second animal — the new
  `infer_video_tracks` entry point refuses them by name for more than one
  animal instead of silently tracking one; tracking a single animal through
  either is unchanged.
  - Written as one plain **three-row DeepLabCut CSV per animal**
    (`animal0.csv`, `animal1.csv`, ...) into a `<video>_animals/` directory
    beside the video — the same format a single-animal run has always
    written, so any tool you point at `animal0.csv` directly (behaviour
    classification, the annotator, cohort speed, training, zone scoring, the
    arena gate) opens it unmodified, with nothing new to teach any of them.
    `n_animals=1` is unaffected: one file at today's path, no subdirectory.
    That's the format, not automatic discovery: every one of those tools
    normally finds its input by asking for "the" pose CSV, and that lookup
    returns nothing for a multi-animal session — so a multi-animal video
    looks untracked to anything that isn't pointed at the file directly.
    **Re-gate tracked CSVs** goes through that same lookup and so skips
    multi-animal sessions outright; it does not work against them at all.
  - A **`_identity.csv` sidecar** records, sparsely, the frames where a
    track's identity was inferred rather than observed — a fragment joined
    across a gap on a plausible speed, or two animals close enough that a
    swap was possible. Consolidation is greedy and longest-first, not a
    global optimum, so this file is what tells an analyst which stretches of
    a crossing to double-check rather than take on faith.
- **A trained behavior model scores a multi-animal session, one ethogram per
  animal.** `classify_pose_tracks` runs the same per-animal scoring a
  single-animal apply always used, once per slot — no retraining, since the
  geometric features it was trained on are unchanged by tracking more than
  one animal. Each animal's ethogram lands beside its own pose CSV
  (`animal0_ethogram.csv`, next to `animal0.csv`), in the same format a
  single-animal ethogram has always used, with no `individual` column:
  Session Review reads an ethogram as a flat list keyed by row position, and
  a shared multi-animal file would silently double-count every frame instead
  of erroring. The **Apply** tab in Behavior Analysis reaches this path
  automatically for a video already tracked multi-animal (with **Reuse
  already-tracked pose CSVs** on, which is the default) and reports which
  animals were scored and where each ethogram landed. It refuses three
  things a multi-animal run cannot yet produce, by name rather than
  silently: a speed-only run, an annotated video, and a CNN sequence model —
  score one animal's CSV at a time via `pose_csv_in` for any of those today.
  Per-animal bouts, stats, and transitions are deliberately not part of this:
  `run_report` has no notion of per-animal identity yet, and that is
  reporting polish deferred rather than forgotten — the ethograms themselves
  are complete and open in Session Review like any other.
- **The behavior annotator labels a multi-animal session one animal at a
  time, and training reads that back per animal too.** Launching the
  annotator on a video tracked with more than one animal asks which slot
  you're labelling this pass; every zone you create is stamped with it, and
  the clip view draws every tracked animal with the one you picked
  highlighted, since two mice in a social assay usually look identical
  otherwise. Re-trimming a zone never moves it to a different animal, even
  when **Resume** brings back a mix of animals into one sitting by replaying
  every zone already saved. The annotations CSV gains an `individual` column
  (missing, or blank, reads as animal 0 — every file written before this
  exists still loads), and the same-behavior overlap check that used to
  forbid a repeated label now also checks *which* animal, so two animals
  grooming at once no longer trips it. On the **Train** tab, add each
  animal's own pose CSV as its own session — GLIDER resolves the one
  annotations file the video's animals share and filters it to that
  session's own animal, so a two-animal video becomes two training sessions
  off one shared file rather than two copies of it.
- **Feature extraction can measure a subject against the nearest other
  animal, though nothing in the Behavior Analysis window turns it on yet.**
  `FeatureSpec.include_social` adds five columns — distance to whichever
  other animal is nearest *that frame* (so it isn't wired to there being
  exactly two), whether that distance is closing or opening, the subject's
  heading toward or away from them, and, for skeletons that name a `snout`
  and a `tail_base`, nose-to-nose and nose-to-tail distance. Off by default,
  so it changes nothing about a model trained before it existed. A model
  that does use it can only ever run offline: the live camera path tracks
  one animal and has nothing to measure a social column against, so GLIDER
  refuses to start live inference with such a model instead of running it
  with a stuck "(waiting...)" overlay. It also can't be combined with
  mirror-augmented training, since mirroring flips the subject but not the
  partner it's measured against, which would put a real animal on the wrong
  side of a mirrored arena. Training gathers the other animals itself — a
  session's other `animal<N>.csv` siblings, the same multi-animal layout the
  Train tab already reads — so
  `train_model(spec=FeatureSpec(include_social=True), ...)` works end to
  end on a multi-animal session; there is just no Train-tab control that
  turns it on yet.

### Changed

- **GLIDER uses PySide6 instead of PyQt6.** PySide6 is the Qt Company's own
  binding and is licensed under the LGPL, where PyQt6 is GPL. Nothing changes
  in how GLIDER looks or works. A desktop install gets PySide6 with the `pc`
  extra. On the Raspberry Pi it now comes from pip with the `rpi` extra
  instead of apt's `python3-pyqt6`: on Bookworm that is PySide6 6.8, the newest
  with a wheel for the Pi there. The Pi also needs `libxcb-cursor0`, which the
  installer, the Pi image and the Pi update script now install.

- **Python 3.12 is the supported version.** CI now tests 3.12 instead of 3.11,
  matching `.python-version` and the release builds, and the README and docs
  say 3.12. `requires-python` still allows 3.11–3.13, because the Raspberry Pi
  installs onto the OS's own Python (3.11 on Bookworm) to reach apt's PyQt6;
  that path is no longer exercised by CI.
- **Session Review measures a range from each session's own zero.** The
  current range, a cohort range marker and the Range stats export all mean
  the same seconds after each animal's flow start (or first video frame),
  converted through that animal's own frames. Phase 1 applied the shown
  animal's *frame* window to everyone, which is a different stretch of
  protocol for any animal whose rig ran longer before flow start or recorded
  at another rate. Exports gain `start_s`, `end_s` and `t0`.
- **Session Review's timeline gestures changed.** A plain drag in the timeline
  now *selects* a range; it used to scrub. Scrub by dragging the ruler or the
  navigator instead. A right-drag no longer selects: right-click opens the
  range menu (Set In / Out here, select the bout, zoom, loop, export, copy the
  timecode).
- **Multi-animal batch tracking no longer writes the four-row DeepLabCut CSV
  — it writes one plain three-row CSV per animal instead, and the four-row
  file is now an opt-in export.** The four-row file was the one place this
  feature didn't match the rest of GLIDER: `PoseData` stayed single-animal
  everywhere else, and every one of the seventeen call sites that read pose
  data — behaviour classification, the annotator, cohort speed, training,
  zone scoring, the arena gate — refused it outright, correctly, because
  scoring one arbitrary animal out of a social recording is the exact
  failure multi-animal tracking exists to end. That refusal also meant those
  tools could not work with a multi-animal session *at all*, four-row file
  or not. Against a three-row file per animal, all seventeen work unchanged.
  Reach the four-row layout, when something outside GLIDER needs it, with
  the new **Export multi-animal DLC CSV** button in Batch Pose Tracking,
  which rebuilds it fresh from the per-animal files so it can't drift from
  them.
  - **This branch already shipped the four-row format once.** Anyone who ran
    a multi-animal batch before this changed has four-row CSVs on disk. They
    still read back with `from_dlc_csv(individual=...)` — the reader is
    unchanged — but they are no longer what a batch run produces, and
    re-tracking that same video now writes the per-animal layout instead of
    updating the four-row file, deleting it in the process — there's no undo.
    Use the export action if you specifically want a four-row file for a
    session that's already on the new layout.

- **`zone_occupancy.csv`'s schema changed under multi-animal tracking, in three
  ways a script reading the old file will not notice until it is already
  wrong.** `object_id` is now the *first* column, not the last — anything
  reading by index reads the wrong field; the branch's own tests needed the
  same edit. A row is now per `(zone, track)` rather than per zone: two
  animals sharing a zone for 100 frames used to write one row of 100 and now
  writes two rows of 100, so summing `frames_in_zone` no longer answers "how
  long was this zone occupied" — it answers "how many animal-frames," which
  double-counts. And a zone nobody ever entered still writes its required
  zero row, but with `object_id` empty; pandas reads that as `NaN`, so
  `groupby("object_id")` silently drops exactly the zero rows this format
  deliberately keeps. `zone_events.csv` is unchanged.

- **`Tools` comes off the menu bar** — File, Edit, Experiment, View, Help
  remain. This is the recorded rule being satisfied rather than bent: a menu
  leaves the bar only once its actions have another *visible* home, and every
  Tools entry now has a card on the **Analyze** tab or a section on
  **Experiment**. The menu is still built and still off the bar only in that
  sense: ++ctrl+k++ reaches all of it, and its shortcuts still work. A test
  fails if a tool is added to the menu without a card, so it cannot quietly
  become palette-only again.

- **SLEAP support moved out of core into the `glider-sleap` plugin.** Point
  GLIDER at the folder SLEAP wrote and it still converts on first selection and
  runs — what changed is where TensorFlow lives. `pip install glider-sleap`
  replaces the `glider[sleap]` extra, which is gone: TensorFlow is a large
  thing to carry for a lab that tracks with YOLO and has never opened SLEAP.
  The plugin still does not depend on `sleap` itself.
  - The dependency floors moved with it, and not cosmetically:
    `tensorflow-cpu>=2.20` (earlier releases publish no 3.13 wheels, which
    would have capped the plugin below GLIDER's own Python range) and
    `tf2onnx>=1.17` (the first release that converts a Keras 3 model, which is
    what any usable TensorFlow loads a SLEAP checkpoint into). Conversion is
    verified end to end on tensorflow-cpu 2.21 with tf2onnx 1.17.

### Removed

- **The macOS and Windows installers.** GLIDER no longer builds a `.dmg` or a
  Windows installer: `packaging/macos`, `packaging/windows`, their release
  workflows and the `pyinstaller` dev dependency are gone. Install from source
  with `install.sh` or `install.ps1`, which also updates GLIDER when run again.
  An installer you already have keeps working but gets no new versions. The
  Raspberry Pi SD-card image is unchanged.

- **Try the Demo.** The start screen's no-hardware demo button is gone, with the
  bundled arena clip, the script that rendered it and its docs page. The `mock`
  driver for the simulated board stays, and a rehearsal still writes the
  tracking CSV when no camera is connected. Files an earlier demo run wrote
  under `Documents/GLIDER/Demo` are left where they are. (LL-114)

### Fixed

- **A pull-up input reads the same on a Raspberry Pi as on an Arduino.** On a
  Pi, a digital input with the pull-up on read inverted: a pin held at ground
  read HIGH, because gpiozero reports such an input as active-low. It now
  reads the wire level, as the Arduino always has, so a button wired to
  ground reads LOW while pressed on both boards. **A Pi experiment built
  around the old reading needs its HIGH and LOW conditions swapped** for
  pull-up inputs; inputs without the pull-up are unchanged.
- **The emergency stop releases a servo on a Raspberry Pi.** It used to drive
  every Pi servo to its centre position and hold it there, since value 0 means
  centre to gpiozero. It now stops the pulses, as it already did on an
  Arduino.
- **Reading an Arduino digital input no longer logs an error each time.** The
  read asked telemetrix-aio for a call it does not have, logged the failure,
  and returned the last reported value. It now returns that value directly.
- **A folder of Batch Pose videos opens in Session Review.** Videos tracked by
  Batch Pose (a video beside its `DLC_` CSV) are now sessions of a cohort, as
  pup-tracked videos already were, and Open recording folder on a folder that
  is no single recording opens every session in it instead of reporting "no
  GLIDER recording". A video that already has a session (its ethogram, its pup
  tracking, or the recording that filmed it) is not listed twice.
- **Batch Pose follows the animal, not an object the model also detects.** A
  rat model over a novel-object arena also scored each dish as a small rat, and
  the single-animal path kept whichever detection was most confident. The track
  sat on a dish before the rat was placed and jumped to one whenever it
  outscored the rat. Each frame now prefers a detection at least 40% of the
  animal's typical size, measured from the video itself, and frames with only an
  undersized detection are blanked, with the `_raw` companion keeping them. On
  one session this recovered about 1,700 frames of the rat and removed 254 jumps.
  `min_body_fraction=None` turns it off.
- **Session Review no longer lends a video another recording's timeline.** A
  folder holding a stray live recording beside tracked videos attached that
  recording to every one of them, so an 11-minute video could be scrubbed for
  only the recording's 54 seconds. A recording is now used only when its own
  video is the session's.

- **Multi-animal batch tracking keeps an animal across a tracker id change.**
  A new id that overlapped the old one for a few frames, filled a hole in an id
  the tracker later gave back, or jumped at the change was refused by every
  slot, and the animal's keypoints were blank from there on. Slots are also no
  longer seeded with one animal before and after a change, which left the other
  animal without a slot. Videos already tracked need re-running with overwrite
  on to pick this up.
- **A dropped Bluetooth peripheral comes back in seconds, and never stops
  trying.** The first retry is immediate, then half a second, a second, and
  every two seconds after that, for as long as the device is in use; before,
  retries started after 5 seconds, backed off to a minute and gave up after
  twelve. A peripheral with an advertised name is looked for by name first,
  because a peripheral using BLE privacy re-advertises at a new address after
  every drop, and scanning for the old one cost each reconnect several seconds
  for nothing.
- **A Maimu resumes its pulse train after a dropout.** It used to come back
  `off`. It now resends its last command, a train for whatever is left of its
  duration. Commands sent while the link is down no longer block the flow and
  then replay in a burst; the newest one is sent on reconnect. The node's
  duty-cycle setting now goes through a `train(on_ms, off_ms, duration_s)`
  action, which the device control panel offers as well.

- **Three examples would not start** (`box_new`, `box_pi_side`, `dispense`):
  they held connections to nodes that no longer existed. Those connections are
  removed; they never loaded, so the experiments behave as before.
- **Behavior-analysis numbers that were wrong, from a deep code review.**
  These change reported results; re-run anything that fed a figure or table.
  - **Bout durations, time-in-state and session length are no longer a third
    of the truth.** Ethogram rows arrive every `predict_every` frames
    (default 3), but the Session Review inspector, epoch table, CSV exports
    and the pool's session length counted rows as frames: a 10 s freeze read
    3.3 s. Zone-occupancy fractions were about 3× too high for the same
    reason. All now use the real frame span.
  - **Mirror augmentation no longer leaks between train and test.** A zone's
    mirrored copy got a different group id than the original, so a
    within-session test split could hold the mirror of a training zone.
    Mirrored poses are now a true reflection about one fixed pivot per
    session, so their speed features match real data.
  - **Cross-validation scores the rows it says it scores.** Background kept
    after thinning is now scored (it was almost never scored, so the
    false-alarm rate rested on almost nothing); the clean-window rule counts
    over every frame as model evaluation does (CV dropped extra rows after
    each session start and gap); macro F1 leaves out classes under the same
    100-frame support floor evaluation uses, and a fold no longer scores 0 for
    a class it never held; the pooled `macro_f1` is recorded beside the fold
    mean. Bout metrics, in CV and evaluation, now count bouts shorter than the
    feature window instead of silently dropping them.
  - **A holdout session is scored under the same clean-window rule** as
    cross-validation and evaluation, so its test accuracy is comparable.
  - **Training refuses an annotations file that holds several animals** when
    no animal is named, as evaluation and cross-validation already did; the
    CNN sequence path refuses it too, scores the same clean windows, and uses
    the same macro F1 definition.
  - **Speed after a tracking dropout is no longer halved.** The first frame
    after a gap has no predecessor; it used to report 0 and average that into
    the next frames, biasing the freezing threshold down and counting as a
    still frame. It is now reported as unknown.
  - **A streamed run (annotated video on) reports whole freeze and dart
    bouts**, the same as a batch run, when the poses are on disk; without them
    it warns that bouts lack their first second.
  - **A frame-rate mismatch between a model and its poses now warns**, and a
    pose file with no recorded rate no longer overrides the rate a run
    recorded with an assumed 30 fps.
  - **Circle zones are circles on widescreen video**, as drawn, not ellipses.
  - **Cached motion features can no longer be read from a different session**
    with the same pose file name.
  - **Event-triggered average SEM is across trials**, not pooled frames, which
    understated it.
  - **The behaviour under the playhead is blank past the end of a windowed
    ethogram**, instead of holding the last label.
  - **A `#` inside a CSV field no longer truncates it** when reading a
    session, and **annotation files are saved atomically**, so a failed save
    leaves the previous file intact.
- **A session whose poses are gone no longer reads every frame at a
  hardcoded 30 fps.** `SessionView.load` fell back to 30 whenever the pose
  CSV could not be found — an offline video, a network share, a copy without
  the DLC sidecar — silently mislabelling every duration and speed on a rig
  recorded at any other rate. Found on a 15.59 fps recording, which read
  every duration and speed at nearly twice its true rate.
  `run.json` already records the fps a run classified at; `SessionView.load`
  now falls back to that, the same way applied thresholds and px_per_mm
  already do. A reachable pose CSV still outranks it, unchanged.
- **An ethogram opened with its recording no longer sits a frame off its
  hardware.** The ethogram counts frames from 0 and the rig's logger from 1;
  every device lane was drawn one frame (about 33 ms) early against the video.
- **Experiment rail entries are the full width of the rail.** A `QToolButton`
  sizes itself to its label, so every entry was a different width and most of
  the rail looked clickable while being inert — you aim at *Mice* and hit
  nothing, because the button stops where the text does.
- **The status strip drops two things it said constantly.** The `— edited`
  marker beside the experiment name is gone; unsaved work is now marked the way
  the platform marks it, through `setWindowModified` — the dot in the close
  button on macOS. That also puts the indicator on the *window*, so it survives
  a runner-mode launch, where there is no strip at all. The **run-state pill is
  hidden while idle** and appears the moment a run starts: idle is the state
  GLIDER is in almost all of the time, and an indicator that is always there
  stops being read, which is the one failure a run-state pill cannot afford.
- **Closing the Multi-Camera window left every camera streaming.** It stopped
  its own poll timer and nothing else, so capture threads ran and camera lights
  stayed on until the app quit. Streaming is now claimed by name, because the
  manager is shared with the camera panel's multi-camera preview and an
  unconditional stop from either window blacked out the other's live preview.
  The window declines to release while a recording is running — closing a
  monitor must never end a run. Reopening it also works again: close stopped
  the poll timer and nothing restarted it, so a reopened window showed dead
  tiles and a status table frozen at whatever it last read.
- **`uv` and `ffmpeg` are found when GLIDER is launched from the Dock.**
  `shutil.which` searches `PATH`, and an app launched from the Dock or Finder
  inherits launchd's, not the shell's — measured on one machine, a single
  directory. uv installs to `~/.local/bin` and Homebrew to `/opt/homebrew/bin`,
  so both were invisible. Since `uv venv` installs no pip, uv is the only
  installer on GLIDER's documented setup, and plugins could not be installed at
  all on macOS unless GLIDER had been started from a terminal. ffmpeg was
  missing on the same machines, silently, taking audio recording with it.
- **An externally-managed environment says so.** A plugin install used to fail
  with PEP 668's own text surfaced as "pip exited with code 1". The check now
  runs before choosing between pip and uv — it defeats both — and names the
  problem and the fix. The marker is deliberately ignored inside a virtual
  environment, as PEP 668 specifies and pip itself does: uv marks the base
  interpreters it manages, so a `uv venv` built from one is perfectly
  installable while its base is not.
- **The first-run walkthrough spotlights things again.** It starts from the
  landing page, and its targets are on the Dashboard — a page of a plain
  `QStackedWidget`. The tour raised `QTabWidget` pages but not bare stacks, so
  all seven targets were on a page that was not showing and every step rendered
  as a centred caption with nothing highlighted.

- **The Experiment and Tools menus are back on the menu bar.** Slimming the bar
  to four menus took both off it, and unlike Hardware and Run neither had
  anywhere else to go — every one of their eight actions has exactly one call
  site, and it is the menu action. That left the command palette as the only
  route to Experiment Settings, Add Subject, Lab Setup, Behavior Analysis,
  Batch Pose Tracking, Session Review, GPU / Device Check and **the plugin
  manager**, in an application where every user is currently a first-time user.
  Five instructions elsewhere in the app were still telling people to use those
  menus, and four pages of documentation with them.
  - The rule is now written down: a menu leaves the bar only when its actions
    already have another *visible* home — a panel button or a toolbar button.
    The palette does not count. Hardware and Run keep theirs; the Hardware panel
    carries Add Board and Add Device, and the toolbar carries Connect, Start and
    Stop.
  - Three actions in those two menus are still palette-only — New Custom Device
    Type, Disconnect All, and Emergency Stop. They are recorded in
    `PALETTE_ONLY_ACTIONS` rather than glossed over, and the instructions that
    pointed at them now name where they actually are.
  - A new test reads every `Menu ▸ Item` string in the source and fails if it
    names a menu that is not on the bar. That is the check that was missing:
    each of those strings stayed perfectly accurate about where the action
    lived, while ceasing to describe anywhere a person could go.

- A BLE device with notifications enabled lost its subscription on the first
  reconnect and stayed silent for the rest of the session — `get_state()`
  returning `None` — with nothing logged.
- The Runner's manual controls called an argument-taking action with no
  arguments, raising `TypeError` on every press.
- The Hardware panel and the Device Control panel reported whether a device
  had ever been initialized, rather than its current link, so a peripheral
  that walked out of range kept reading "Ready".
- `plugins/glider-maimu/tests` was missing from `testpaths`, so a bare
  `pytest` never collected that plugin's suite.

### Added

- **Rehearse a closed loop from a recording.** **Camera → Live behavior → Rehearse from video…** plays a clip through the live path instead of the camera: the classifier runs, the nodes fire, and the hardware is driven for real, on footage where you already know what the animal did. Frames are never skipped — the live feature extractor uses unit frame spacing, so a dropped frame inflates exactly the kinematics the model keys on — so a run that cannot keep up reports its worst lag instead, which is also the number that says whether the rig will hold up live. Real-time and as-fast-as-possible modes classify identically (`compute_features` never reads fps); they differ only in whether they can answer "does inference keep up?".
- **Maimu moves out of core into an installable plugin, `glider-maimu`.** The device and node are unchanged; what changed is that they are no longer bundled. One lab's stimulator does not belong in every install, and moving it made it the first real consumer of the plugin node extension points — which is the only way to find out whether they are good enough. Two gaps surfaced doing it and are fixed here: a plugin node could not declare its canvas ports (the editor now reads them off the node's own `NodeDefinition` instead of falling back to a generic one-in-one-out, which also fixes every built-in node missing from the hand-written table), and a plugin node could not be bound to a device (a node now declares `REQUIRES_DEVICE`, which `HardwareNode` sets, instead of the editor matching a hardcoded list of type names).
- **Maimu BLE stimulator** — a `Maimu` device type with the peripheral's GATT layout built in (**Add Device → Maimu → Scan**, no UUIDs to paste), and a **Maimu** node in the library's I/O section offering Mode (On / Off / Pulse) with a period and duration, instead of a Device Action node writing `"500,10"` by hand. Unlike the generic BLE devices, its shutdown writes `off` before disconnecting — the firmware runs a pulse autonomously, so an emergency stop that only dropped the link would leave the device stimulating.
- **DeepLabCut and SLEAP pose models** — a `PoseBackend` seam behind the three places GLIDER loaded a pose net lets DeepLabCut single-animal and SLEAP single-instance models drive live camera inference, offline classification, and batch runs. They run through `onnxruntime` (new `glider[pose-onnx]` extra), after a one-time export performed in your own DeepLabCut or SLEAP environment with `tools/export_pose_onnx.py` — GLIDER never imports `deeplabcut` or `sleap`, which is what keeps it installable on Python 3.11-3.13 and on the Pi. Ultralytics YOLO `.pt` weights are unchanged: that path is a pass-through over the same code as before. Multi-animal architectures, including SLEAP top-down and bottom-up, are rejected by name rather than silently scoring one arbitrary animal.
- **Drag-and-drop on the camera panel** — a pose model (folder, `.pt`, or `.onnx`), a behavior model (`.pkl`), or a video can be dropped anywhere on the panel and is routed to the right slot by type. One drop can fill several slots; a drop while live behavior is running is refused rather than half-applied.
- **Keypoint names are read from the model** — a dropped DeepLabCut or SLEAP folder fills the keypoint-names field from its own config, in training order, and locks it. Order is not cosmetic: with `auto_angles`, angle columns are named after the keypoints at given indices, so a re-ordering yields all-NaN columns and uniformly blank predictions with nothing raising. The live classifier now also rejects names whose *order* disagrees with the behavior model, not just their count.
- **A decode parity harness** (`pytest -m pose_parity`) comparing our DeepLabCut/SLEAP decoding against output from the source tools. It cannot run in CI — it needs real weights plus the reference CSV those tools produced — and skips unless `GLIDER_POSE_FIXTURES` names a fixture directory. The rest of the pose suite proves the decode maths is self-consistent, not that it agrees with DeepLabCut and SLEAP; only this closes that gap.
- Documentation: "Pose models: YOLO, DeepLabCut, and SLEAP", covering the export step, the folder layout, and why the export happens in your environment rather than GLIDER's.

### Fixed

- `gui/pose_batch/window.py` imported `glider.vision.pose.model_meta` inside a `try`/`except ImportError`, but that module was never committed on any branch — the `except` was the only branch that ever ran, so the batch window's keypoint-name reader always returned `None`. The function now exists and the seam is gone.

- **Harp device support, as an installable plugin** — `glider-harp`, a separate plugin distribution living in `plugins/glider-harp`, adds a Harp transport board and a schema-driven Harp device: binary frame decoding with resync after line noise, a register cache, and a background reader draining the port. Harp stays a plugin; GLIDER keeps the master clock.
- Core support the Harp work needed, usable by any driver: a device can declare **multiple state columns** and the `DataRecorder` expands them into CSV headers and per-row values; a device that degrades mid-recording writes a **warning row** into the CSV instead of failing silently; a pulled cable is survived and noted in the recording rather than ending it.
- **PyPI release workflow for glider-harp** — `.github/workflows/release-glider-harp.yml` publishes the plugin to PyPI via Trusted Publishing (OIDC — no API token stored anywhere), driven by namespaced tags (`glider-harp-v*`) with a guard that refuses a tag disagreeing with the package version. `glider-harp` 0.1.0 is published on PyPI.
- **Plugin catalogue and installer** — **Tools → Plugins…** opens a non-modal window listing a curated catalogue of published plugins, with search and All / Installed / Available filters. Install runs `pip` — or `uv pip install --python …` when the environment has no pip — as a subprocess targeting GLIDER's own interpreter, and streams its output onto the row; failures render inline on the row that caused them, with pip's message verbatim, never in a modal. A newly installed plugin loads without a restart; upgrading one already in use does not, and the window says so. Rows offer Disable / Enable / Reload — there is no uninstall.
- A plugin that installs but then fails to import reads as **Not loaded**, with the import error on its own row, rather than as a green "Enabled". pip succeeding and the plugin working are different things, and the load error was previously recorded and then discarded.
- A row whose catalogue entry has an unreadable `glider_requires` says so instead of taking the window down. The index arrives over the network and nothing validates its fields, so `"1.0"` where `">=1.0"` was meant is data, not a crash.
- A failure that stops the Plugins window opening at all now reaches the user as a message box, instead of a garbage-collection-time warning behind a menu item that appeared to do nothing. Opening the window twice reuses the one that is already up.
- Plugin catalogue resolution with three sources in order — the live index, the last cached copy, then the copy bundled in the release. The window's footer permanently names which one won and how old it is: the catalogue is curated, installing runs arbitrary code with GLIDER's privileges, and that footer is where the trust question is answered.
- Compatibility gate: a plugin declaring a `glider_requires` specifier the running version does not satisfy is shown greyed out with both versions named, rather than offering an Install that pip would then decline.
- Documentation: "Installing plugins from the catalogue" in the Custom Devices & Plugins guide.

### Changed

- The Maimu node's Mode / Period / Duration are now rendered from a declared `PROPERTIES_SCHEMA` rather than a hardcoded branch in the editor. One deliberate loss: the schema form has no notion of one field depending on another, so Period and Duration no longer grey out outside Pulse mode — that cue moved into their help text.
- Entry points of the `module:Class` shape now register the class, instead of calling it and discarding the result.
- Desktop theme: styling for the Plugins window — card rows, the seven state pills, filter chips, the pip transcript and the indeterminate progress bar — added to `desktop.qss`. The plugin card and dialog set no colours from Python at all, so the whole surface stays restylable from the stylesheet.
- The Plugins window shows the version pip actually installed, not the one the catalogue advertised, and no longer hides a row at the moment its install completes when a filter is active.
- **Reload** says when a package registers no entry points, rather than reporting "Reloaded." for having reloaded nothing.
- Documentation now describes what **Disable** really does: it skips the plugin at the *next* load, does not unregister anything already registered, and is not saved across restarts. The previous text claimed the opposite. Disable's behaviour is unchanged; only the claims about it are.

### Fixed

- **One `.glider` format.** GLIDER had two readers/writers that could not read each other's files: `ExperimentSession` (File > Save / File > Open, and every file in `examples/`) and `ExperimentSerializer` (`save_experiment`/`load_experiment`, and therefore `glider --file`). Passing `glider --file` any file the GUI had saved — which is every file that exists — raised `SchemaValidationError` uncaught during startup. The session format is now the one format the app reads and writes; files in the old serializer format are detected and converted on load, and rewritten in the current format when next saved.
- **Camera, zone and manual-control settings survive `save_experiment`/`load_experiment`.** The serializer schema had no `camera`, `zones` or `manual_controls` block, so a round trip through it silently dropped all three.
- **CV settings actually persist now.** The vision block (detection backend, model path, keypoint names) was only ever written by `save_experiment`, which nothing in the GUI calls — so File > Save never recorded the operator's model choice and reopening lost it. The session format carries a `vision` block, and File > Save writes it. A file without one leaves the live CV configuration alone rather than stomping it with defaults, and a backend that degraded at runtime for missing weights still saves the configured choice, not the degradation.
- `save_experiment` adopts flow-engine nodes and connections the session model does not have, so a graph built directly on the engine rather than through the editor still saves. The adoption is additive: it can never empty the flow of a session whose engine has not been populated yet.
- Opening an experiment no longer stacks its boards and devices on top of the previously open one's, and no longer leaves the session in INITIALIZING — a state in which it would then refuse to start.
- **Hardware-node device bindings survive a `.glider` round-trip through the serialization layer.** `ExperimentSerializer` never recorded which device a node was bound to — `NodeSchema` had no field for it, the save path only wrote `get_state()` (which does not include the device), and the load path passed no `device_id` to `create_node`. So a file written by `save_experiment`, or opened with `glider --file …`, came back with every Output / Input / Device Action node unbound. Schema 1.2.0 adds an optional `device_id` on a node, resolved to the same key the device is saved under; it is omitted when there is no binding, and older readers ignore it. (The GUI's File > Save / File > Open path goes through `ExperimentSession`, which already persisted bindings — this brings the two into agreement.)
- Clearing a node's device in the properties panel now unbinds the runtime node instead of leaving the previous device attached. Combined with the above, a stale binding would otherwise have been written straight back into the file on the next save.
- A flow engine asked to restore a node's device binding without a hardware manager says so in the log, rather than leaving the node silently unbound.
- A device whose settings include a key named `name` — every BLE device, which uses it for the advertised local name — could not be added or loaded at all: `add_device`/`add_device_multi_pin` took the display name as `name=` and splatted the rest, so the two collided and raised `TypeError: got multiple values for keyword argument 'name'`. Both now take a `settings=` dict; `**kwargs` still works and still wins on a conflict. This affected the existing `BLE` (read/notify/write) device type as well as the new Maimu.
- The plugin installer now works on the documented setup. `uv venv` + `uv sync` creates an environment **without pip**, and the installer ran `sys.executable -m pip`, which failed immediately. It now uses pip when the interpreter has it and falls back to `uv pip install --python <GLIDER's interpreter>` otherwise — the `--python` is what keeps the plugin in GLIDER's environment. Neither being available is reported on the row, not raised.
- A catalogue entry can carry **direct `requirements`** — PEP 508 strings appended to the install command. uv honours a pre-release marker only on a *direct* requirement, so this is what lets `glider-harp` (whose dependency pins `harp-protocol>=0.5.0rc1`, pre-release-only upstream) install through the catalogue in uv-built environments; under pip the field is a no-op.

## [1.0.0] — 2026-08-07

Initial public release. This is the version described in Bradham et al.
(2026) and the release that manuscript's results were produced from.

### Major features

- Visual flow programming for experimental protocols.
- Direct GPIO / serial / I²C / camera control across Arduino, Raspberry Pi, and PC.
- Multi-camera capture with YOLO + ByteTrack object tracking and zone enter/exit events.
- UCLA Miniscope V4 integration (LED + electrowetting-lens focus control).
- Touchscreen-optimised "runner mode" for Pi kiosk deployment.
- One-file `.glider` JSON experiment storage with embedded metadata.
- Live behavior-state classification (resting / walking / darting / freezing).
- Synchronous CSV logging of every trial event and per-frame tracking position.
- Audio playback and recording nodes.
- Plugin system for user-supplied node and driver extensions.
- In-app updater (GitHub Releases).
- Atomic `.glider` save via `tempfile.mkstemp` + `os.replace`.
- Pi-gen image build pipeline (`packaging/pi/`) for turnkey kiosk SD-card images.
- Inno Setup installer pipeline (`packaging/windows/`) for Windows distribution.
- **Live behavior classifier** wired into the camera panel: `LiveBehaviorClassifier` + `BehaviorInferenceWorker`, with a live == offline feature-parity test guard.
- **Interactive onboarding tour** (`gui/onboarding/`): spotlight overlay + callout card walking new users through the Node Library, panel tabs, Hardware, canvas, Properties, Camera, and Run. Offered on first launch (Take the Tour / Skip) in Builder mode; replayable anytime from Help → Replay Tutorial.
- **GPU/accelerator diagnostics**: `glider --gpu-check` CLI flag and Tools → GPU / Device Check menu action, reporting CUDA/MPS/CPU availability and the device inference will use.
- **macOS packaging** (`packaging/macos/`): PyInstaller spec producing `GLIDER.app` (with camera/microphone usage descriptions) and a one-command local `build.sh` that packages `GLIDER-<version>-<arch>.dmg`. Unsigned for now; per-arch (arm64/x86_64).
- Local Windows installer build script (`packaging/windows/build.ps1`) and local Pi image build script (`packaging/pi/build.sh`) — one-command equivalents of the CI workflows for building on your own machines.

### Added

- `LICENSE` file (MIT).
- `CITATION.cff` for academic citation.
- `CHANGELOG.md` (this file).
- `CONTRIBUTING.md` covering dev setup, code style, hardware contribution, and `.glider` file-format change procedure.
- `SECURITY.md` for responsible disclosure of safety-relevant bugs (e.g., Pi sudoers rule, hardware-safety regressions).
- Comprehensive `README.md` covering what GLIDER does, supported hardware, install across all four platforms, CLI options, citation, troubleshooting, and known limitations.
- `.github/workflows/ci.yml` — test + lint + type-check + PyInstaller smoke build on every push and PR, across Python 3.11/3.12/3.13 on Ubuntu/Windows/macOS. *(correction: at release the test matrix ran Python 3.11 only across the three OSes, the PyInstaller smoke build had been removed, and mypy is advisory — it runs but does not fail CI)*
- Parametric test asserting every registered node class round-trips its `get_state()` through `set_state()` without loss (catches `property_names`-style silent state drops in CI).
- Parametric test asserting every exported node class registers with the `FlowEngine` (catches the "node in the library but engine can't instantiate it" class of bug).
- Round-trip test `tests/unit/serialization/test_serializer.py` covering save → load → save with at least one board, one device, one node, and one connection (catches the API-mismatch class of bug in the apply path).

### Changed

- **Apple Silicon (MPS) acceleration**: behavior-classifier inference and live YOLO detection now resolve CUDA → MPS → CPU instead of silently falling back to CPU on Macs. Training keeps its deterministic CUDA-or-CPU path.
- HiDPI scale-factor rounding changed from `PassThrough` to `RoundPreferFloor` so 1px borders stay crisp at scaled macOS resolutions and on external displays.
- Desktop theme: dock separators blend into the panel background, the node-editor canvas no longer draws a contrasting border, and tabbed-dock tabs stretch the full width of the tab bar.
- `diagnose()`/`format_gpu_info()` no longer advise reinstalling a CUDA wheel on macOS (where CUDA is not applicable); they report MPS as the platform accelerator instead.
- Python version policy unified across `pyproject.toml`, classifiers, `black` target, `ruff` target, `mypy` config, CI matrix, and README — all now **3.11 / 3.12 / 3.13**.
- `requires-python` tightened from `>=3.10,<3.14` to `>=3.11,<3.14` (the codebase uses `match` statements and `X | None` unions, which require 3.10+; we standardise on 3.11 as the floor since 3.10 is not CI-tested).
- `[tool.ruff] target-version = "py311"` added.
- `pyproject.toml` `[dev]` extras group consolidated: now uses `GLIDER[pc,vision,i2c]` self-reference rather than duplicating individual dependencies (no more drift when bumping a `[vision]` pin).
- `uv.lock` is now tracked (was gitignored). Reproducible installs for the application.
- `__main__.spec` (the auto-generated PyInstaller stub at repo root) deleted. `packaging/windows/glider.spec` is the canonical spec; new contributors building locally are no longer routed to the broken stub.
- Removed install one-liner curl-pipe-bash references from the README; the `install.sh` / `install.ps1` scripts they pointed at do not exist and the pattern is a supply-chain risk.
- **Runner UI replaced by a customizable Dashboard.** The four-tab Runner view was replaced by a customizable 2×2 quadrant Dashboard (`gui/dashboard/`) shared by both the desktop and Pi surfaces, with bidirectional Builder↔Dashboard switching. Each quadrant hosts a user-pickable panel (camera, hardware, run control, experiment info, etc.). *(correction: before release the Pi surface was returned to the four-tab RunnerShell, which fits the 480px touchscreen; the quadrant Dashboard is the desktop-only operator view)*
- ~2,500 LOC of dead `gui/` code purged (`runner/dashboard.py`, `runner/widget_factory.py`, `widgets/touch_widgets.py`, `widgets/device_card.py`, `controllers/hardware_controller.py`, `controllers/device_control_controller.py`, `panels/experiment_panel.py`). Active runner UI is the quadrant Dashboard in `gui/dashboard/`; active hardware UI is `panels/hardware_panel.py`; etc.
- CI now runs unit + integration tests with coverage, type-check (mypy), lint (ruff), format check (black), and a PyInstaller smoke build that asserts `dist/glider/glider --version` succeeds. *(correction: the PyInstaller smoke build was removed before release, and mypy is advisory — it does not fail CI)*

### Fixed

- **Serializer apply path was structurally broken.** `_apply_hardware_config` called `add_board(board_type=…)` (the real kwarg is `driver_type`), `_apply_flow_config` passed a class as the first positional to `create_node` (it expects a `node_id: str`), called the non-existent `flow_engine.connect(…)` (the real methods are `create_connection` and `connect_nodes`), and the save path iterated `flow_engine.connections.items()` (the underlying attribute is `_connections: list[dict]`, accessed via `get_connections()`). Every `.glider` save and every load crashed; `glider --file path.glider` was non-functional and the experiments in `examples/` could not be loaded. All four API mismatches are fixed and covered by a round-trip test.
- **Half the node library was unreachable from the editor.** Hardware nodes (DigitalWrite, DigitalRead, AnalogRead, PWMWrite, ServoWrite, DeviceAction, DeviceRead), interface widgets (Button, Toggle, Slider, NumericInput, Label, Gauge, Chart, LEDIndicator), math nodes (Add, Subtract, Multiply, Divide, MapRange, Clamp), comparison nodes (Threshold, InRange), Toggle (logic), and PID were defined and exported but never registered with the `FlowEngine` — the Builder library showed them but `create_node(type_str, …)` returned `None`. Each module now exposes a `register_*_nodes` function that is invoked from `GliderCore._register_builtin_nodes`, and a parametric test asserts the registry is complete.
- **`_extract_node_properties` always returned an empty dict.** It iterated `getattr(node, "property_names", [])`, but no node class defined `property_names`. Every node-local parameter (camera index, GPIO pin, threshold, ITI duration, PWM value) was silently dropped on every save. Now extracts via the per-node `get_state()` API.
- **`HardwareManager.emergency_stop` could hang on one stuck device.** Per-device `await device.shutdown()` and per-board `await board.emergency_stop()` are now wrapped in `asyncio.wait_for(..., timeout=DEVICE_IO_TIMEOUT_S)` and run via `asyncio.gather(..., return_exceptions=True)` so a single hung device cannot block the rest of the e-stop sequence.
- **`_handle_flow_complete` raced `stop_experiment` without taking `_experiment_lock`.** When the flow reached an `EndExperiment` node concurrently with the operator clicking STOP, two shutdown sequences ran against the same recorders and devices. `_handle_flow_complete` now acquires the same lock and short-circuits if the session is already in a stop state.
- **ERROR state was invisible to the operator.** `_on_core_state_change` only mutated a QSS `statusState` property and a status-bar string; `_on_core_error` emitted an `error_occurred` signal that had zero subscribers. After a partial-failure stop, operators could not distinguish "transient error" from "hardware output still driving." `error_occurred` is now wired through the existing `_notify_user` helper, and `_on_core_state_change` opens an explicit critical modal when entering ERROR.
- **`_run_async` swallowed coroutine exceptions silently.** The done-callback only discarded the task from the pending set; `task.exception()` was never inspected. Emergency-stop or hardware-action failures vanished into Python's "Task exception was never retrieved" message at GC time. Now uses `glider.core.async_utils.log_task_exception` so exceptions surface in the log and through `_notify_user`.
- **`closeEvent` busy-spun without sleep and raced shutdown with task cancellation.** Replaced the spin loop with `asyncio.gather(..., return_exceptions=True)` to drain cancelled tasks before invoking `_core.shutdown()`.
- **Miniscope LED and EWL public-API methods accepted unbounded values.** `set_led_power` and `set_ewl_focus` stored the raw user value into `self._settings.*` before any clamping; internal helpers clamped before sending to hardware, so the GUI slider and lab notebook value diverged from the actual hardware value. Public methods now validate and raise `ValueError` on out-of-range input; the GUI surfaces the error inline; `CameraSettings.from_dict` validates loaded values.
- **`tracking_logger` CSV writes were unprotected.** A disk-full or USB unplug during recording would terminate the log silently, leak the file handle, and leave `is_recording` lying to the UI. All `writerow`/`flush`/`close` calls are now wrapped in try/except with a `_failed` flag, a registered `writer_error` callback (mirroring `VideoRecorder`'s pattern), and the file is rotated to a `.csv.partial` suffix until a clean `stop()` renames it.
- **Auto-reconnect made exactly one attempt then died.** The reconnect task exited because `connect()` failure transitioned state to `ERROR`, breaking the `while _state == RECONNECTING` predicate. Re-firing `start_reconnect()` short-circuited because the now-finished task reference was still non-None. Fixed: the task clears its handle in `finally`, the loop predicate now uses `_auto_reconnect and not is_connected`, and exponential backoff (5 → 10 → 30 → 60 s capped) replaces fixed-interval retries. Error callbacks fire on each failure for UI visibility.
- **`CustomDeviceRunner` bypassed `PinManager`.** Pin conflicts between custom devices and standard devices were undetected — two devices could claim the same pin without raising. Now allocates pins through the board's `PinManager` and refuses binding on `PinConflictError`.
- **`_initialized` was never cleared on shutdown for 6 of 7 device classes.** After `shutdown → initialize(fails) → shutdown`, the second shutdown thought it was still initialized and could write to a board that had been disconnected and reconnected. Every concrete `shutdown()` now clears the flag in a `try/finally`.
- **`TelemetrixBoard.set_pin_mode` and `disconnect` still blocked the qasync loop up to 10 seconds.** Other writers had been wrapped in `asyncio.to_thread`; these two were missed. Now all `_call_telemetrix` invocations are async, so a wedged USB cable cannot freeze the GUI during pin configuration or graceful shutdown.

### Removed

- `_exec_callbacks` channel on `ExecNode` and `ZoneInputNode`. The registrar `on_exec()` was never called from anywhere, so every node firing `exec_output(index)` via the inherited dispatch produced nothing. Node `exec_output` now routes through `_update_callbacks` (the channel the FlowEngine subscribes to) with output-name resolution.

### Known limitations

- **Engine data-flow propagation** between data nodes is not yet wired — math/comparison/display nodes show real values for hardware reads they're directly subscribed to, but chained `Add(A,B) → Threshold → LED` reactive flows are limited. Tracked as a 1.1 architectural item.
- **`ZoneInputNode` live wiring** from the CV processor's frame loop to per-node `update_zone_state` calls is staged but uses an interim direct-call pathway pending a `ZoneOrchestrator` event-bus refactor.
- **GUI test surface is shallow.** `pytest-qt` infrastructure is configured but only a smoke test asserts main-window construction.
- **macOS first-class platform support is community-supported** for 1.0.0. Mac CI matrix and `.dmg` build with notarization are planned for 1.1.
- **Windows installer is unsigned.** Azure Trusted Signing planned for 1.1.


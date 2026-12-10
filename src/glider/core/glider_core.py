"""
GLIDER Core - The central orchestrator.

The main controller that initializes the event loop, loads plugins,
manages the ExperimentSession, and coordinates between hardware
and flow execution.
"""

import asyncio
import json
import logging
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from glider.core import flow_clock
from glider.core.boxes import BoxHardwareView, BoxRecording, box_folder_name, find_subject
from glider.core.data_recorder import DataRecorder
from glider.core.error_text import short_reason
from glider.core.event_logger import DeviceEventLogger
from glider.core.experiment_session import (
    ConnectionConfig,
    ExperimentSession,
    NodeConfig,
    SessionState,
)
from glider.core.flow_engine import FlowEngine
from glider.core.flow_loop import estop_entry, on_flow_loop
from glider.core.hardware_manager import HardwareManager
from glider.core.live_signals import LiveSignalBus
from glider.vision.arena import ArenaCalibration
from glider.vision.audio_recorder import AudioRecorder, mux_audio_video
from glider.vision.camera_manager import CameraManager
from glider.vision.cv_processor import CVProcessor, CVSettings
from glider.vision.multi_camera_manager import MultiCameraManager
from glider.vision.multi_video_recorder import MultiVideoRecorder
from glider.vision.tracking_logger import TrackingDataLogger
from glider.vision.video_recorder import ACTIVE_STATES, VideoRecorder

if TYPE_CHECKING:
    from glider.plugins.plugin_manager import PluginManager

logger = logging.getLogger(__name__)

# Upper bound on one device's initialize() before a start gives up on it. Far
# above a normal init (a BLE connect is a few seconds) but finite, so a wedged
# device cannot hold the experiment lock -- and with it Stop -- forever.
DEVICE_INIT_TIMEOUT_S = 30.0


class GliderCore:
    """
    Central orchestrator for GLIDER.

    Responsibilities:
    - Initialize and manage the event loop
    - Load and manage plugins
    - Coordinate ExperimentSession, HardwareManager, and FlowEngine
    - Handle system signals and emergency shutdown
    """

    def __init__(self):
        """Initialize the GLIDER core."""
        self._session: ExperimentSession | None = None
        self._hardware_manager = HardwareManager()
        self._flow_engine = FlowEngine(self._hardware_manager)
        # Carries per-frame vision results from whichever component is running
        # inference to the nodes that react to them. Vision runs on a worker
        # thread and the flow on the asyncio loop, so they cannot call each
        # other directly; this is the hop between them.
        self._live_signals = LiveSignalBus()
        self._flow_engine.set_live_signals(self._live_signals)
        self._plugin_manager: PluginManager | None = None
        self._data_recorder = DataRecorder(self._hardware_manager)
        # Event logger captures per-edge / per-write device events, complementary
        # to the periodic state samples written by data_recorder. Together with
        # the frame-aligned data_recorder rows (camera-driven mode), this makes
        # video <-> tracking <-> device joins a single-key operation.
        self._event_logger = DeviceEventLogger(self._hardware_manager)
        # Fold runtime settings mutations (e.g. an HX711 tare offset) back
        # into the session as they happen, so they persist and the session
        # goes dirty — waiting until save_session would be too late for the
        # unsaved-changes prompt that decides whether a save happens at all.
        self._hardware_manager.register_device_settings_callback(self._on_device_settings_changed)

        # Vision components
        self._camera_manager = CameraManager()
        self._cv_processor = CVProcessor()
        # The CV processor works out zone enter/exit every frame; this is what
        # lets a Zone Input node hear it.
        self._cv_processor.on_zone_update(self._live_signals.publish_zones)
        self._video_recorder = VideoRecorder(self._camera_manager)
        self._tracking_logger = TrackingDataLogger()
        self._audio_recorder = AudioRecorder()
        self._calibration: ArenaCalibration | None = None

        # Multi-camera support
        self._multi_camera_manager = MultiCameraManager()
        self._multi_video_recorder = MultiVideoRecorder(self._multi_camera_manager)
        self._multi_camera_enabled = False

        # Multi-box runs: each box's own session (folder, recorders, camera),
        # keyed by box name; rebuilt at every start. See glider.core.boxes.
        self._box_recordings: dict[str, BoxRecording] = {}
        self._box_finish_tasks: set[asyncio.Task] = set()
        self._recording_dir: Path | None = None

        self._initialized = False
        self._shutting_down = False
        self._experiment_lock = asyncio.Lock()
        # Bumped by every emergency_stop. The e-stop does not take the
        # experiment lock (it must never wait), so a start that is connecting
        # hardware compares this before and after each await to learn that it
        # was e-stopped underneath and must not carry on to RUNNING.
        self._estop_count = 0
        # Strong references to fire-and-forget tasks (flow teardown, event
        # recording). asyncio only weakly references tasks; without retaining
        # them here, a task like _handle_flow_complete — which drives all
        # devices to a safe LOW state — could be garbage-collected before it
        # runs. Mirrors FlowEngine._running_tasks.
        self._background_tasks: set[asyncio.Task] = set()
        self._recording_enabled = True  # Auto-record experiments by default
        self._video_recording_enabled = True  # Auto-record video when camera connected
        self._annotated_video_enabled = True  # Also save annotated video with tracking overlays
        self._cv_processing_enabled = True  # Enable CV processing by default
        # A rehearsal plays a video through the live path in place of the
        # camera. Set while one is starting the run, so the tracking logger
        # records it even on a machine with no camera connected.
        self._rehearsal_feed = False

        # Flow timing anchors (monotonic, immune to wall-clock drift / NTP).
        # ``_flow_start_monotonic`` is captured the moment the flow engine
        # is told to start (the last step of ``start_experiment``), and
        # ``_flow_end_monotonic`` is captured at the very FIRST line of
        # ``_handle_flow_complete`` / ``_stop_experiment_locked``, *before*
        # any teardown I/O. This decouples the reported flow duration from
        # the variable cost of stopping recorders / setting devices low /
        # transitioning state, which previously made a ``Delay(10s)`` flow
        # display as 10.11s-10.43s run-to-run.
        self._flow_start_monotonic: float | None = None
        self._flow_end_monotonic: float | None = None
        # Wall-clock siblings of the monotonic anchors. Captured at the
        # same instants but using time.time() so they can be cross-
        # referenced with output-file timestamps (which are all Unix
        # epoch). Used to:
        #   - emit ``flow_marker`` rows into the event log (analysts grep
        #     for the wall-clock boundaries of the flow), and
        #   - drive ``set_flow_anchor()`` on the tracking + data
        #     recorders so each frame/sample carries a flow-relative
        #     ``flow_elapsed_ms`` column (analysts plot ethograms /
        #     rasters with t=0 at flow start, no offset math).
        self._flow_start_wall: float | None = None
        self._flow_end_wall: float | None = None

        # Callbacks
        self._session_callbacks: list[Callable[[ExperimentSession], None]] = []
        self._state_callbacks: list[Callable[[SessionState], None]] = []
        self._error_callbacks: list[Callable[[str, Exception], None]] = []

        # Register hardware error handling
        self._hardware_manager.on_error(self._on_hardware_error)
        self._flow_engine.on_error(self._on_flow_error)
        # A stalled or crashed camera leaves recorders running on no frames;
        # surface it to the operator instead of only logging it.
        self._camera_manager.on_error(lambda msg: self._notify_error("camera", RuntimeError(msg)))
        self._multi_camera_manager.on_error(
            lambda cid, msg: self._notify_error(f"camera:{cid}", RuntimeError(msg))
        )
        # A writer that dies mid-run (disk full, share dropped) otherwise only
        # reaches the log while the run carries on recording nothing.
        self._video_recorder.set_error_callback(lambda exc: self._notify_error("video", exc))
        self._multi_video_recorder.set_error_callback(lambda exc: self._notify_error("video", exc))
        self._tracking_logger.set_writer_error_callback(
            lambda exc: self._notify_error("tracking", exc)
        )
        self._flow_engine.on_box_complete(self._on_box_complete)
        self._flow_engine.on_flow_complete(self._on_flow_complete)
        self._flow_engine.on_node_update(self._on_node_update)

    @property
    def session(self) -> ExperimentSession | None:
        """Current experiment session."""
        return self._session

    @property
    def last_flow_duration_s(self) -> float | None:
        """Duration of the most recent flow, in seconds.

        Computed as ``_flow_end_monotonic - _flow_start_monotonic``.
        Returns ``None`` if no flow has completed yet, or while one is
        still running (only ``_flow_start_monotonic`` set).

        This is the operator's truth-of-record for "how long did the
        experiment take." It does NOT include pre-flow recorder setup
        or post-flow teardown — only the time between the engine being
        told to start and the engine signaling completion (or the user
        clicking STOP). Use this in the runner timer's final display
        and in output-file duration footers.
        """
        if self._flow_start_monotonic is None or self._flow_end_monotonic is None:
            return None
        return self._flow_end_monotonic - self._flow_start_monotonic

    @property
    def hardware_manager(self) -> HardwareManager:
        """Hardware manager instance."""
        return self._hardware_manager

    @property
    def flow_engine(self) -> FlowEngine:
        """Flow engine instance."""
        return self._flow_engine

    @property
    def plugin_manager(self) -> "PluginManager | None":
        """Plugin manager instance, or None before ``_load_plugins`` has run.

        None is a real state on a cold start, not a defect: callers must say so
        rather than presenting an empty plugin list, which reads as a broken
        index instead of an uninitialised one.
        """
        return self._plugin_manager

    @property
    def live_signals(self) -> LiveSignalBus:
        """Bus carrying live vision results to nodes in the running flow."""
        return self._live_signals

    @property
    def data_recorder(self) -> DataRecorder:
        """Data recorder instance."""
        return self._data_recorder

    @property
    def camera_manager(self) -> CameraManager:
        """Camera manager instance."""
        return self._camera_manager

    @property
    def cv_processor(self) -> CVProcessor:
        """CV processor instance."""
        return self._cv_processor

    @property
    def video_recorder(self) -> VideoRecorder:
        """Video recorder instance."""
        return self._video_recorder

    @property
    def tracking_logger(self) -> TrackingDataLogger:
        """Tracking data logger instance."""
        return self._tracking_logger

    @property
    def event_logger(self) -> DeviceEventLogger:
        """Device event logger instance (per-edge / per-write event log)."""
        return self._event_logger

    @property
    def calibration(self) -> ArenaCalibration | None:
        """The live camera's arena, which carries its real-world scale (#212)."""
        return self._calibration

    @calibration.setter
    def calibration(self, arena: ArenaCalibration | None) -> None:
        self._calibration = arena

    @property
    def multi_camera_manager(self) -> MultiCameraManager:
        """Multi-camera manager instance."""
        return self._multi_camera_manager

    @property
    def multi_video_recorder(self) -> MultiVideoRecorder:
        """Multi-video recorder instance."""
        return self._multi_video_recorder

    @property
    def multi_camera_enabled(self) -> bool:
        """Whether multi-camera mode is enabled."""
        return self._multi_camera_enabled

    @multi_camera_enabled.setter
    def multi_camera_enabled(self, value: bool) -> None:
        """Enable or disable multi-camera mode."""
        self._multi_camera_enabled = value
        self._multi_camera_manager.enabled = value

    @property
    def video_recording_enabled(self) -> bool:
        """Whether automatic video recording is enabled."""
        return self._video_recording_enabled

    @video_recording_enabled.setter
    def video_recording_enabled(self, value: bool) -> None:
        """Enable or disable automatic video recording."""
        self._video_recording_enabled = value

    @property
    def annotated_video_enabled(self) -> bool:
        """Whether annotated video recording (with tracking overlays) is enabled."""
        return self._annotated_video_enabled

    @annotated_video_enabled.setter
    def annotated_video_enabled(self, value: bool) -> None:
        """Enable or disable annotated video recording."""
        self._annotated_video_enabled = value

    @property
    def cv_processing_enabled(self) -> bool:
        """Whether CV processing is enabled."""
        return self._cv_processing_enabled

    @cv_processing_enabled.setter
    def cv_processing_enabled(self, value: bool) -> None:
        """Enable or disable CV processing."""
        self._cv_processing_enabled = value

    @property
    def rehearsal_feed(self) -> bool:
        """Whether the run about to start is fed by a rehearsal, not a camera.

        Without it the tracking CSV was written only with a camera connected,
        so a rehearsal on a machine with none -- the no-hardware demo, or a
        lab laptop -- drove the hardware and recorded no tracking at all.
        """
        return self._rehearsal_feed

    @rehearsal_feed.setter
    def rehearsal_feed(self, value: bool) -> None:
        self._rehearsal_feed = bool(value)

    @property
    def recording_enabled(self) -> bool:
        """Whether automatic recording is enabled."""
        return self._recording_enabled

    @recording_enabled.setter
    def recording_enabled(self, value: bool) -> None:
        """Enable or disable automatic recording."""
        self._recording_enabled = value

    def set_recording_directory(self, path: Path) -> None:
        """Set the directory for recording data files (CSV, video, tracking)."""
        self._recording_dir = Path(path)
        self._data_recorder.set_output_directory(path)
        self._video_recorder.set_output_directory(path)
        self._multi_video_recorder.set_output_directory(path)
        self._tracking_logger.set_output_directory(path)
        self._event_logger.set_output_directory(path)
        self._audio_recorder.set_output_directory(path)

    def set_recording_interval(self, interval: float) -> None:
        """Set the sampling interval for recording (in seconds)."""
        self._data_recorder.sample_interval = interval

    @property
    def is_initialized(self) -> bool:
        """Whether the core is initialized."""
        return self._initialized

    @property
    def state(self) -> SessionState:
        """Current session state."""
        return self._session.state if self._session else SessionState.IDLE

    @property
    def is_experiment_busy(self) -> bool:
        """True while a start/stop is mid-flight (the experiment lock is held).

        Lets the GUI refuse a manual function run during the window where an
        experiment is starting but ``state`` has not yet flipped to RUNNING.
        """
        return self._experiment_lock.locked()

    def on_session_change(self, callback: Callable[[ExperimentSession], None]) -> None:
        """Register callback for session changes."""
        self._session_callbacks.append(callback)

    def on_state_change(self, callback: Callable[[SessionState], None]) -> None:
        """Register callback for state changes."""
        self._state_callbacks.append(callback)

    def on_error(self, callback: Callable[[str, Exception], None]) -> None:
        """Register callback for errors."""
        self._error_callbacks.append(callback)

    def _notify_session_change(self) -> None:
        """Notify session change callbacks."""
        for callback in self._session_callbacks:
            try:
                callback(self._session)
            except Exception as e:
                logger.error(f"Session callback error: {e}")

    def _notify_state_change(self, state: SessionState) -> None:
        """Notify state change callbacks."""
        for callback in self._state_callbacks:
            try:
                callback(state)
            except Exception as e:
                logger.error(f"State callback error: {e}")

    def _notify_error(self, source: str, error: Exception) -> None:
        """Notify error callbacks."""
        for callback in self._error_callbacks:
            try:
                callback(source, error)
            except Exception as e:
                logger.error(f"Error callback failed: {e}")

    def _on_hardware_error(self, source: str, error: Exception) -> None:
        """Handle hardware errors."""
        logger.error(f"Hardware error from {source}: {error}")
        self._notify_error(f"hardware:{source}", error)

    def _on_flow_error(self, source: str, error: Exception) -> None:
        """Handle flow errors.

        A node that raised has ended its branch, so the protocol can no longer
        reach EndExperiment and whatever it last drove stays driven. Stop the
        run (recorders closed, devices to safe state) rather than leave it
        RUNNING with outputs live.
        """
        logger.error(f"Flow error from {source}: {error}")
        self._notify_error(f"flow:{source}", error)
        if self._session is not None and self._session.state in (
            SessionState.RUNNING,
            SessionState.PAUSED,
        ):
            self._create_background_task(self._stop_after_node_failure(source))

    async def _stop_after_node_failure(self, source: str) -> None:
        async with self._experiment_lock:
            if self._session is None or self._session.state not in (
                SessionState.RUNNING,
                SessionState.PAUSED,
            ):
                return  # already stopped by someone else
            logger.error(f"Stopping experiment: node '{source}' failed")
            await self._stop_experiment_locked()

    def _on_node_update(self, node_id: str, output_name: str, value: Any) -> None:
        """Handle node output updates — record events for audio playback, etc."""
        if not self._data_recorder.is_recording:
            return

        node = self._flow_engine.get_node(node_id)
        if node is None:
            return

        # Record audio playback events
        if node.name == "AudioPlayback":
            if output_name == "playing" and value:
                import os

                filename = os.path.basename(str(value))
                self._create_background_task(
                    self._data_recorder.record_event("AudioPlayback", filename)
                )
            elif output_name == "error" and value:
                self._create_background_task(
                    self._data_recorder.record_event("AudioPlaybackError", str(value))
                )

    def _on_box_complete(self, box: str) -> None:
        """One box of a multi-box run reached its End.

        Marks it in the event log and drives that box's devices to their
        safe state, leaving any device another running box still uses. The
        run itself, and its recorders, carry on until the last box ends.
        """
        self._event_logger.record_flow_marker(f"end:{box}")
        rec = self._box_recordings.get(box)
        if rec is not None:
            rec.mark_ended("end")
            if rec.event_logger is not None:
                rec.event_logger.record_flow_marker("end")
        if not self._flow_engine.boxes_running:
            # The last box: _on_flow_complete follows, sets everything low and
            # stops every recorder, this box's included.
            return
        in_use: set[str] = set()
        for other in self._flow_engine.boxes_running:
            in_use.update(self._flow_engine.box_devices(other))
        to_low = [d for d in self._flow_engine.box_devices(box) if d not in in_use]
        task = self._create_background_task(self._finish_box(box, to_low))
        self._box_finish_tasks.add(task)
        task.add_done_callback(self._box_finish_tasks.discard)

    # ------------------------------------------------------------------
    # Multi-box sessions
    # ------------------------------------------------------------------

    @property
    def box_recordings(self) -> dict[str, BoxRecording]:
        """This run's (or the last run's) per-box sessions, by box name."""
        return dict(self._box_recordings)

    async def _start_box_recordings(self, session_epoch: float, failures: list[str]) -> None:
        """Give every box of a multi-box run its folder, recorders and camera.

        Problems go into *failures*, which refuses the start: a box whose
        camera is missing would otherwise run its whole session unfilmed.
        """
        self._box_recordings = {}
        self._multi_video_recorder.clear_camera_destinations()
        boxes = self._flow_engine.box_names()
        if not boxes:
            return
        run_dir = self._recording_dir or self._data_recorder._output_dir
        experiment_name = self._session.metadata.name or "experiment"
        cameras = self._multi_camera_manager.cameras
        claimed: dict[str, str] = {}

        for box in boxes:
            settings = self._flow_engine.box_settings(box)
            folder = Path(run_dir) / box_folder_name(box)
            subject = find_subject(self._session, settings["subject"])
            if settings["subject"] and subject is None:
                failures.append(
                    f"{box}: subject '{settings['subject']}' is not in this experiment's subjects"
                )
            camera_id = settings["camera"] or None
            if camera_id is not None:
                if camera_id in claimed:
                    failures.append(
                        f"{box}: camera {camera_id} is already used by {claimed[camera_id]}"
                    )
                elif not (self._video_recording_enabled and self._multi_camera_enabled):
                    failures.append(
                        f"{box}: has camera {camera_id}, but multi-camera recording is off"
                    )
                elif camera_id not in cameras:
                    failures.append(f"{box}: camera {camera_id} is not connected")
                else:
                    claimed[camera_id] = box
                    self._multi_video_recorder.set_camera_destination(
                        camera_id, folder, f"{experiment_name}_{box}"
                    )
            devices = self._flow_engine.box_devices(box)
            rec = BoxRecording(
                box=box, folder=folder, subject=subject, camera_id=camera_id, devices=devices
            )
            self._box_recordings[box] = rec
            try:
                folder.mkdir(parents=True, exist_ok=True)
            except OSError as e:
                failures.append(f"{box}: could not create {folder}: {short_reason(e)}")
                continue

            if not self._recording_enabled:
                continue
            view = BoxHardwareView(self._hardware_manager, devices)
            name = f"{experiment_name}_{box}"
            events = DeviceEventLogger(view, folder)
            events.set_box(box, subject)
            events.set_session_epoch(session_epoch)
            data = DataRecorder(view, folder, sample_interval=self._data_recorder.sample_interval)
            data.set_box(box, subject)
            data.set_session_epoch(session_epoch)
            data.set_camera_driven(False)  # frames come from the primary camera only
            try:
                await events.start(name, self._session)
                rec.event_logger = events
                await data.start(name, self._session)
                rec.data_recorder = data
            except Exception as e:
                logger.error(f"Failed to start {box}'s recorders: {e}")
                failures.append(f"{box} recorders: {short_reason(e)}")

    async def _stop_box_recorders(self, rec: BoxRecording) -> None:
        """Stop one box's event log and data CSV (event log first, as for the run)."""
        for recorder in (rec.event_logger, rec.data_recorder):
            if recorder is not None and recorder.is_recording:
                try:
                    await recorder.stop()
                except Exception as e:
                    logger.error(f"Failed to stop {rec.box}'s {type(recorder).__name__}: {e}")

    async def _finish_box(self, box: str, to_low: list[str]) -> None:
        """A box reached its End mid-run: make it safe, then close its session.

        Devices go low first, so the box's own event log records it.
        """
        rec = self._box_recordings.get(box)
        if to_low:
            await self._shutdown_devices(to_low)
        if rec is None or rec.finished:
            return
        await self._stop_box_recorders(rec)
        if rec.camera_id is not None:
            try:
                await self._multi_video_recorder.stop_camera(rec.camera_id)
            except Exception as e:
                logger.error(f"Failed to stop {box}'s camera {rec.camera_id}: {e}")
        rec.finished = True
        rec.write_manifest()
        logger.info(f"Box '{box}' session saved to {rec.folder}")

    async def _finish_all_boxes(self) -> list[BoxRecording]:
        """Close every box session still open (the run is ending). Returns them."""
        if self._box_finish_tasks:
            await asyncio.gather(*list(self._box_finish_tasks), return_exceptions=True)
        closing = [rec for rec in self._box_recordings.values() if not rec.finished]
        for rec in closing:
            rec.mark_ended("stopped")
            if rec.event_logger is not None:
                rec.event_logger.record_flow_marker("end")
            await self._stop_box_recorders(rec)
            rec.finished = True
        return closing

    async def _shutdown_devices(self, device_ids: list[str]) -> None:
        await asyncio.gather(
            *(self._hardware_manager.shutdown_device(d) for d in device_ids),
            return_exceptions=True,
        )

    def _on_flow_complete(self) -> None:
        """Handle flow completion (EndExperiment reached).

        Capture ``_flow_end_monotonic`` HERE — synchronously, before the
        teardown task even gets scheduled — so the reported flow duration
        reflects the actual logical end of the flow (when EndExperiment
        fired) rather than when teardown happens to finish. This is what
        keeps ``Delay(10s)`` reporting exactly 10s instead of 10s plus
        the variable I/O cost of stopping recorders + setting devices
        low + atomic-renaming output files.

        Also captures the wall-clock end and writes the ``end`` flow
        marker to the event log NOW — before _stop_recorders() tears
        the event logger down. The marker's wall-clock matches the
        same instant the monotonic anchor sees, so the event-log
        boundary, the runner timer, and the recorder footer all agree.
        """
        if self._flow_start_monotonic is not None:
            self._flow_end_monotonic = time.monotonic()
            self._flow_end_wall = time.time()
            # Stamp the boundary into the event log before teardown
            # closes it. Safe to call when not recording — it no-ops.
            self._event_logger.record_flow_marker("end")
        logger.info("Flow completed - transitioning to READY state")
        # Schedule the async completion handler (retained in
        # _background_tasks so it cannot be GC'd before teardown runs)
        self._create_background_task(self._handle_flow_complete())

    @staticmethod
    def _log_task_exception(task: asyncio.Task) -> None:
        """Log exceptions from fire-and-forget tasks."""
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.error(f"Unhandled error in background task: {exc}", exc_info=exc)

    def _create_background_task(self, coro) -> asyncio.Task:
        """Create a fire-and-forget task, retaining a strong reference until done."""
        task = asyncio.create_task(coro)
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        task.add_done_callback(self._log_task_exception)
        return task

    async def _handle_flow_complete(self) -> None:
        """Async handler for flow completion."""
        # Stop the flow engine
        await self._flow_engine.stop()
        await self._stop_recorders()

        # Set all devices to safe state
        await self._set_all_devices_low()

        # Update session state
        if self._session:
            self._session.state = SessionState.READY

    async def initialize(self, load_plugins: bool = True) -> None:
        """Initialize the GLIDER core.

        Args:
            load_plugins: False for ``--no-plugins``; no plugin code is imported.
        """
        if self._initialized:
            return

        logger.info("Initializing GLIDER Core...")

        # Register built-in nodes FIRST (before initializing flow engine)
        # This ensures _node_registry is populated before ryvencore registration
        self._register_builtin_nodes()

        # Initialize flow engine (registers nodes with ryvencore session)
        self._flow_engine.initialize()

        # Load plugins
        if load_plugins:
            await self._load_plugins()

        # Load declarative custom devices from the device library (safe: data,
        # not code) and register them as device types.
        self._load_device_library()

        # Create new session
        self._session = ExperimentSession()
        self._session.on_state_change(self._notify_state_change)

        self._initialized = True
        logger.info("GLIDER Core initialized successfully")

    def _register_builtin_nodes(self) -> None:
        """Register built-in node types with the flow engine."""
        try:
            from glider.nodes.experiment_nodes import register_experiment_nodes

            register_experiment_nodes(self._flow_engine)
        except Exception as e:
            logger.error(f"Failed to register experiment nodes: {e}")

        try:
            from glider.nodes.control_nodes import register_control_nodes

            register_control_nodes(self._flow_engine)
        except Exception as e:
            logger.error(f"Failed to register control nodes: {e}")

        try:
            from glider.nodes.logic.flow_nodes import register_logic_nodes

            register_logic_nodes(self._flow_engine)
        except Exception as e:
            logger.error(f"Failed to register logic nodes: {e}")

        try:
            from glider.nodes.flow_function_nodes import register_flow_function_nodes

            register_flow_function_nodes(self._flow_engine)
        except Exception as e:
            logger.error(f"Failed to register flow function nodes: {e}")

        try:
            from glider.nodes.vision.zone_nodes import register_zone_nodes

            register_zone_nodes(self._flow_engine)
        except Exception as e:
            logger.error(f"Failed to register zone nodes: {e}")

        try:
            from glider.nodes.vision.behavior_nodes import register_behavior_nodes

            register_behavior_nodes(self._flow_engine)
        except Exception as e:
            logger.error(f"Failed to register behavior nodes: {e}")

        try:
            from glider.nodes.interface.audio_nodes import register_audio_nodes

            register_audio_nodes(self._flow_engine)
        except Exception as e:
            logger.error(f"Failed to register audio nodes: {e}")

        try:
            from glider.nodes.interface.video_nodes import register_video_nodes

            register_video_nodes(self._flow_engine)
        except Exception as e:
            logger.error(f"Failed to register video nodes: {e}")

        try:
            from glider.nodes.interface import register_interface_nodes

            register_interface_nodes(self._flow_engine)
        except Exception as e:
            logger.error(f"Failed to register interface (input + display) nodes: {e}")

        try:
            from glider.nodes.hardware import register_hardware_nodes

            register_hardware_nodes(self._flow_engine)
        except Exception as e:
            logger.error(f"Failed to register hardware nodes: {e}")

        try:
            from glider.nodes.logic import (
                register_comparison_nodes,
                register_logic_control_nodes,
                register_math_nodes,
            )

            register_math_nodes(self._flow_engine)
            register_comparison_nodes(self._flow_engine)
            register_logic_control_nodes(self._flow_engine)
        except Exception as e:
            logger.error(f"Failed to register math/comparison/logic-control nodes: {e}")

    async def _load_plugins(self) -> None:
        """Load plugins from the plugin directory."""
        try:
            from pathlib import Path

            from glider.core.config import get_config
            from glider.plugins.plugin_manager import PluginManager

            cfg = get_config().plugins
            extra_dirs = [Path(p) for p in cfg.plugin_dirs]
            self._plugin_manager = PluginManager(
                plugin_dirs=extra_dirs or None,
                enable_directory_plugins=cfg.enable_directory_plugins,
            )
            await self._plugin_manager.discover_plugins()
            await self._plugin_manager.load_plugins()
        except ImportError:
            logger.warning("Plugin manager not available")
        except Exception as e:
            logger.error(f"Error loading plugins: {e}")

    def _load_device_library(self) -> None:
        """Register declarative custom devices from the device library."""
        try:
            from glider.core.config import get_config
            from glider.core.device_library import load_and_register_all

            load_and_register_all(get_config().paths.devices_dir)
        except Exception as e:
            logger.error(f"Error loading device library: {e}")

    def new_session(self) -> ExperimentSession:
        """Create a new experiment session."""
        if self._session and self._session.is_dirty:
            logger.warning("Discarding unsaved changes in current session")

        # Clear the flow engine to reset state
        self._flow_engine.clear()

        self._session = ExperimentSession()
        self._session.on_state_change(self._notify_state_change)
        self._notify_session_change()
        logger.info("Created new session")
        return self._session

    def load_session(self, file_path: str) -> ExperimentSession:
        """
        Load an experiment session from file.

        Args:
            file_path: Path to the session file

        Returns:
            Loaded session
        """
        logger.info(f"Loading session from {file_path}")
        return self.adopt_session(self.read_session_file(file_path), file_path)

    def read_session_file(self, file_path: str | Path) -> ExperimentSession:
        """Parse a ``.glider`` file into a session without making it current.

        Lets a caller check everything it derives from the file (zones, say)
        before :meth:`adopt_session` swaps it in, so a file that fails halfway
        does not leave the old experiment half-replaced.
        """
        return self._read_session_file(file_path)

    def adopt_session(self, session: ExperimentSession, source: str | Path) -> ExperimentSession:
        """Make an already-read *session* the current one, as a load does."""
        # Clear the flow engine to reset state
        self._flow_engine.clear()

        self._session = session
        self._session.on_state_change(self._notify_state_change)
        self._apply_vision_settings(self._session.vision, source)
        self._notify_session_change()
        return self._session

    def _read_session_file(self, file_path: str | Path) -> ExperimentSession:
        """Read a ``.glider`` file in either historical format.

        The session format is the one the app writes, and the one every file in
        ``examples/`` uses. Files written by the old ``save_experiment`` used
        the ExperimentSerializer schema instead, and the two are not mutually
        readable -- so those are detected and routed through the serializer.
        Saving such a file afterwards rewrites it in the session format.
        """
        from glider.serialization import is_schema_format

        # The file is written as UTF-8 (atomic_write_text); the locale codec
        # (cp1252 on Windows) would garble or refuse any non-ASCII name.
        with open(file_path, encoding="utf-8") as f:
            data = json.load(f)
        if not is_schema_format(data):
            return ExperimentSession.load(str(file_path))

        logger.info("%s is in the legacy serializer format; converting on load", file_path)
        from glider.serialization import ExperimentSerializer

        serializer = ExperimentSerializer()
        schema = serializer.load(Path(file_path))
        session = ExperimentSession()
        # No managers passed: this fills the session model only, so the caller
        # populates hardware and flow identically for both formats.
        serializer.apply_to_session(schema, session)
        if schema.vision.settings:
            session.set_vision(dict(schema.vision.settings))
        # Adopt the path so File > Save rewrites it in the current format
        # rather than forcing a Save As.
        session._file_path = str(file_path)
        return session

    def _apply_vision_settings(self, settings: dict[str, Any], source: str | Path) -> None:
        """Push a file's vision block onto the CV processor.

        Absent for every file written before the block existed -- leave the
        processor's current settings alone rather than stomping them with
        defaults, so opening an older experiment does not silently discard the
        operator's model choice.
        """
        if not settings:
            return
        try:
            self._cv_processor.update_settings(CVSettings.from_dict(settings))
        except Exception:
            logger.exception(
                "Could not apply vision settings from %s; keeping current CV configuration",
                source,
            )

    async def load_experiment(self, file_path: Path) -> None:
        """
        Load an experiment from file using the serialization layer.

        Args:
            file_path: Path to the .glider experiment file
        """
        self.load_session(str(file_path))

        # Opening a file replaces the experiment, so start from a clean
        # manager: without this, opening a second file stacks its boards and
        # devices on top of the first one's.
        self.populate_hardware_from_session()
        self.setup_flow()

        logger.info(f"Loaded experiment: {self._session.name}")

    async def save_experiment(self, file_path: Path) -> None:
        """
        Save the current experiment to file.

        Args:
            file_path: Path to save the .glider file
        """
        if self._session is None:
            raise RuntimeError("No session to save")

        self._adopt_flow_engine_graph()
        self.save_session(str(file_path))
        logger.info(f"Saved experiment to {file_path}")

    def _adopt_flow_engine_graph(self) -> None:
        """Copy flow-engine nodes and connections the session model lacks.

        ``save_experiment`` used to serialize the *flow engine*, while the file
        format serializes the session model. The graph editor keeps both in
        step, so the GUI is unaffected -- but code that builds a graph directly
        on the engine (scripts, and the golden-path test) would otherwise save
        an empty flow.

        Additive only. A session freshly loaded from a file has its nodes in
        the model and nothing in the engine until ``setup_flow`` runs, so
        replacing rather than merging here could empty a saved experiment.
        """
        engine = self._flow_engine
        type_names = {engine.get_node_class(name): name for name in engine.get_available_nodes()}
        device_keys = {id(d): dev_id for dev_id, d in self._hardware_manager.devices.items()}

        known_nodes = {node.id for node in self._session.flow.nodes}
        for node_id, node in engine.nodes.items():
            if node_id in known_nodes:
                continue
            position = getattr(node, "gui_position", None)
            if isinstance(position, dict):
                position = (float(position.get("x", 0.0)), float(position.get("y", 0.0)))
            elif not isinstance(position, tuple):
                position = (0.0, 0.0)
            device = getattr(node, "device", None)
            self._session.add_node(
                NodeConfig(
                    id=node_id,
                    node_type=type_names.get(type(node), type(node).__name__),
                    position=position,
                    state=node.get_state() if hasattr(node, "get_state") else {},
                    device_id=device_keys.get(id(device)) if device is not None else None,
                    visible_in_runner=bool(getattr(node, "_visible_in_runner", False)),
                )
            )

        known_connections = {conn.id for conn in self._session.flow.connections}
        for conn in engine.get_connections():
            if conn["id"] in known_connections:
                continue
            self._session.add_connection(
                ConnectionConfig(
                    id=conn["id"],
                    from_node=conn["from_node"],
                    from_output=conn["from_output"],
                    to_node=conn["to_node"],
                    to_input=conn["to_input"],
                    connection_type=conn.get("type", "data"),
                )
            )

    def _on_device_settings_changed(self, device_id: str, device) -> None:
        """Adopt a device's runtime settings mutation into the session."""
        if self._session is None:
            return
        if self._session.get_device(device_id) is None:
            return  # a device the session doesn't track; nothing to persist
        self._session.update_device(device_id, settings=dict(device.config.settings))

    def save_session(self, file_path: str | None = None) -> str:
        """
        Save the current session to file.

        Args:
            file_path: Path to save to (uses existing if None)

        Returns:
            Path to saved file
        """
        if self._session is None:
            raise RuntimeError("No session to save")
        self.sync_session_for_save()
        return self._session.save(file_path)

    def sync_session_for_save(self) -> None:
        """Copy live runtime state into the session so a save captures it.

        ``save_session`` calls this; so does anything that serializes the
        session without saving it (e.g. save-as-preset's copy).
        """
        if self._session is None:
            return

        # Runtime-mutated device settings (e.g. an HX711 tare offset) live on
        # the device instances; the session serializes its own DeviceConfig
        # copies. Sync any drift before saving so those mutations persist.
        for device_id, device in self._hardware_manager.devices.items():
            session_config = self._session.get_device(device_id)
            if session_config is not None and session_config.settings != device.config.settings:
                self._session.update_device(device_id, settings=dict(device.config.settings))

        # Persist the operator's CV *configuration*. settings (not
        # active_backend) is deliberate: a processor that degraded at runtime
        # because the weights were missing must not write that degradation back
        # as the choice.
        self._session.set_vision(self._cv_processor.settings.to_dict())

    @on_flow_loop
    async def setup_hardware(self) -> bool:
        """
        Set up hardware from the current session.

        Creates board and device instances from session configuration.

        Returns:
            True if all hardware set up successfully
        """
        if self._session is None:
            raise RuntimeError("No session loaded")
        if (
            self._session.state
            in (
                SessionState.RUNNING,
                SessionState.PAUSED,
                SessionState.STOPPING,
            )
            or self._experiment_lock.locked()
        ):
            raise RuntimeError("Cannot set up hardware while an experiment is running")

        self._session.state = SessionState.INITIALIZING

        try:
            return await self._create_hardware_from_session()
        except Exception as e:
            logger.error(f"Error setting up hardware: {e}")
            return False

    async def _create_hardware_from_session(self) -> bool:
        """Async spelling of :meth:`populate_hardware_from_session`."""
        return self.populate_hardware_from_session(clear_first=False)

    def populate_hardware_from_session(self, clear_first: bool = True) -> bool:
        """Instantiate the session's boards and devices. Opens no connections.

        The single implementation behind ``setup_hardware`` and File > Open.
        The GUI previously carried its own copy that guessed the driver as
        ``"telemetrix" if driver_type == "arduino" else "pigpio"``, so every
        board that was neither Arduino nor Pi -- a Bluetooth adapter, a serial
        board -- came back as PiGPIO and the devices on it could not
        initialise. It also had no way to set ``board_type`` or
        ``auto_reconnect``, both of which the shipped examples carry.

        Deliberately free of any session-state change: opening a file must not
        leave the session in INITIALIZING, which would then refuse to start.

        Args:
            clear_first: Drop existing hardware first, so opening a second file
                replaces the first one's boards rather than stacking onto them.
                False when adding to hardware that is already set up.

        Returns:
            False if any board or device failed; the rest are still created, so
            one unknown driver cannot stop a file from opening.
        """
        if self._session is None:
            raise RuntimeError("No session loaded")

        if clear_first:
            self._hardware_manager.clear()

        success = True
        for board_config in self._session.hardware.boards:
            # Adding to existing hardware: rebuilding a board that is already
            # there would orphan the live one (open port, outputs energised).
            if not clear_first and self._hardware_manager.get_board(board_config.id):
                continue
            try:
                self._hardware_manager.build_board(board_config)
            except Exception as e:
                logger.error(f"Failed to create board {board_config.id}: {e}")
                success = False

        for device_config in self._session.hardware.devices:
            if not clear_first and self._hardware_manager.get_device(device_config.id):
                continue
            try:
                self._hardware_manager.build_device(device_config)
            except Exception as e:
                logger.error(f"Failed to create device {device_config.id}: {e}")
                success = False

        return success

    @on_flow_loop
    async def connect_hardware(self) -> dict[str, bool]:
        """
        Connect to all configured hardware.

        Returns:
            Dictionary of board_id -> success
        """
        if self._session is None:
            raise RuntimeError("No session loaded")

        self._session.state = SessionState.INITIALIZING

        # Connect boards
        results = await self._hardware_manager.connect_all()

        # Initialize devices on connected boards
        if any(results.values()):
            device_results = await self._hardware_manager.initialize_all_devices()
            results.update({f"device:{k}": v for k, v in device_results.items()})

        # Update session state
        if all(results.values()):
            self._session.state = SessionState.READY
        else:
            self._session.state = SessionState.ERROR

        return results

    async def _ensure_devices_initialized(self) -> None:
        """Ensure all devices are initialized before starting experiment."""
        for device_id, device in self._hardware_manager.devices.items():
            if not getattr(device, "_initialized", False):
                logger.info(f"Initializing device: {device_id}")
                try:
                    await asyncio.wait_for(device.initialize(), timeout=DEVICE_INIT_TIMEOUT_S)
                except TimeoutError:
                    logger.error(
                        "Initializing device %s timed out after %.0fs",
                        device_id,
                        DEVICE_INIT_TIMEOUT_S,
                    )
                except Exception as e:
                    logger.error(f"Failed to initialize device {device_id}: {e}")

    def setup_flow(self) -> None:
        """Set up the flow graph from the current session."""
        if self._session is None:
            raise RuntimeError("No session loaded")

        self._flow_engine.load_from_session(self._session)

    @on_flow_loop
    async def start_experiment(self) -> None:
        """Start running the experiment."""
        async with self._experiment_lock:
            await self._start_experiment_locked()

    async def _start_experiment_locked(self) -> None:
        """Internal start implementation, called under _experiment_lock."""
        if self._session is None:
            raise RuntimeError("No session loaded")

        estops = self._estop_count

        def check_not_estopped() -> None:
            # connect_hardware ends by setting READY (or ERROR) itself, which
            # would paper over the e-stop's ERROR and let the start go on.
            if self._estop_count != estops:
                if self._session is not None:
                    self._session.state = SessionState.ERROR
                raise RuntimeError("Emergency stop during start; the experiment was not started")

        # Allow starting from IDLE state too (will connect hardware first)
        if self._session.state == SessionState.IDLE:
            logger.info("Connecting hardware before starting experiment...")
            await self.connect_hardware()
            check_not_estopped()

        # Always ensure devices are initialized before starting
        # (they may not be initialized if user manually connected hardware)
        await self._ensure_devices_initialized()
        check_not_estopped()

        if self._session.state not in (SessionState.READY, SessionState.PAUSED, SessionState.IDLE):
            raise RuntimeError(f"Cannot start experiment in state: {self._session.state}")

        logger.info("Starting experiment")

        # Set up flow from session if not resuming
        if self._session.state != SessionState.PAUSED:
            self.setup_flow()
            failures = self._flow_engine.load_failures
            if failures:
                # Running what did load would record a partial protocol as if
                # it were the whole one.
                raise RuntimeError(
                    "The flow did not load completely, so the experiment was not started:\n"
                    + "\n".join(failures)
                )
            box_errors = self._flow_engine.box_errors()
            if box_errors:
                # A box with no End would keep the run going forever, and an
                # unnamed Start among boxes would end everything at its End.
                raise RuntimeError(
                    "The boxes in this flow are not set up, so the experiment was not "
                    "started:\n" + "\n".join(box_errors)
                )

        prior_state = self._session.state
        try:
            await self._start_recorders_and_flow(check_not_estopped)
        except BaseException:
            # A4: nothing half-started survives a failed start: close what did
            # open (so the next Start does not reuse stale files) and restore
            # the state so Start is offered again -- unless an e-stop landed
            # meanwhile, which must stay ERROR.
            logger.error("Start failed; rolling back recorders and flow")
            await self._flow_engine.stop()
            await self._stop_recorders()
            self._session.state = SessionState.ERROR if self._estop_count != estops else prior_state
            raise

    async def _start_recorders_and_flow(
        self, check_not_estopped: Callable[[], None] | None = None
    ) -> None:
        """Start every enabled recorder, then the flow. Raises if any fails.

        ``check_not_estopped`` raises if an e-stop landed while the recorders
        were starting; it runs before the state goes RUNNING.
        """
        # A3: a recorder that fails to start must not leave an hours-long run
        # without its data; collect them and refuse the start.
        failures: list[str] = []

        # Shared session epoch — captured once, before any recorder is
        # started, and propagated to all three recorders so their
        # `elapsed_ms` columns share t=0. Without this, each recorder
        # anchors elapsed_ms to its own `start_time`, which differs by
        # tens of milliseconds because the recorders are started
        # sequentially below. With it, joining the device CSV, the event
        # log, and the tracking CSV on `elapsed_ms` becomes exact.
        import time as _time

        session_epoch = _time.time()
        self._data_recorder.set_session_epoch(session_epoch)
        self._event_logger.set_session_epoch(session_epoch)
        self._tracking_logger.set_session_epoch(session_epoch)

        # Multi-box runs: each box's folder, recorders and camera.
        await self._start_box_recordings(session_epoch, failures)

        # Start data recording if enabled. When a camera is connected and
        # CV processing is on, the recorder switches to camera-driven mode
        # so each row of the device-state CSV is anchored to a camera frame
        # (one row per processed frame, with a `frame` column that matches
        # the tracking CSV and the MP4 frame index). Otherwise it falls
        # back to the periodic timer loop.
        if self._recording_enabled and not self._data_recorder.is_recording:
            experiment_name = self._session.metadata.name or "experiment"
            camera_driven = self._cv_processing_enabled and self._camera_manager.is_connected
            self._data_recorder.set_camera_driven(camera_driven)
            try:
                file_path = await self._data_recorder.start(experiment_name, self._session)
                mode = "camera-driven" if camera_driven else "timer-driven"
                logger.info(f"Recording data ({mode}) to: {file_path}")
            except Exception as e:
                logger.error(f"Failed to start recording: {e}")
                failures.append(f"data recorder: {short_reason(e)}")

        # Start the device event logger if enabled. It subscribes to
        # per-board output callbacks (write_digital/analog/servo) and to
        # per-pin input callbacks for input-capable devices, so every state
        # transition shorter than the sampling interval is still captured.
        if self._recording_enabled and not self._event_logger.is_recording:
            experiment_name = self._session.metadata.name or "experiment"
            try:
                event_path = await self._event_logger.start(experiment_name, self._session)
                logger.info(f"Recording device events to: {event_path}")
            except Exception as e:
                logger.error(f"Failed to start event logger: {e}")
                failures.append(f"event logger: {short_reason(e)}")

        # Start video recording if enabled and camera is connected
        experiment_name = self._session.metadata.name or "experiment"
        if self._video_recording_enabled:
            # Check for multi-camera mode
            if self._multi_camera_enabled and self._multi_camera_manager.camera_count > 0:
                try:
                    # Record annotated video with tracking overlays if CV is enabled (primary only)
                    record_annotated = self._annotated_video_enabled and self._cv_processing_enabled
                    video_paths = await self._multi_video_recorder.start(
                        experiment_name, record_annotated=record_annotated
                    )
                    for cam_id, path in video_paths.items():
                        logger.info(f"Recording {cam_id} video to: {path}")
                    for rec in self._box_recordings.values():
                        if rec.camera_id is not None:
                            rec.video_path = video_paths.get(rec.camera_id)
                            if rec.video_path is None:
                                failures.append(
                                    f"{rec.box}: camera {rec.camera_id} did not start recording"
                                )
                    if record_annotated:
                        logger.info("Also recording annotated video (primary camera only)")
                except Exception as e:
                    logger.error(f"Failed to start multi-camera video recording: {e}")
                    failures.append(f"multi-camera video: {short_reason(e)}")
            elif self._camera_manager.is_connected:
                try:
                    # Single camera mode
                    record_annotated = self._annotated_video_enabled and self._cv_processing_enabled
                    video_path = await self._video_recorder.start(
                        experiment_name, record_annotated=record_annotated
                    )
                    logger.info(f"Recording video to: {video_path}")
                    if record_annotated:
                        logger.info("Also recording annotated video with tracking overlays")
                except Exception as e:
                    logger.error(f"Failed to start video recording: {e}")
                    failures.append(f"video: {short_reason(e)}")

        # Start audio recording if configured
        audio_device_name = self._session.camera.audio_device_name
        if audio_device_name:
            device_index = AudioRecorder.resolve_device_by_name(audio_device_name)
            if device_index is None:
                logger.warning(f"Audio device '{audio_device_name}' not found")
                failures.append(
                    f"audio: device '{audio_device_name}' not found "
                    "(reconnect it or clear the audio device)"
                )
            else:
                # Update cached index
                self._session.camera.audio_device_index = device_index
                if not AudioRecorder.is_ffmpeg_available():
                    logger.warning(
                        "FFmpeg not found — audio will be saved as .wav but not muxed into video"
                    )
                try:
                    audio_path = await self._audio_recorder.start(
                        experiment_name, device_index=device_index
                    )
                    if audio_path:
                        logger.info(f"Recording audio to: {audio_path}")
                except Exception as e:
                    logger.error(f"Failed to start audio recording: {e}")
                    failures.append(f"audio: {short_reason(e)}")

        # Start tracking logger if CV processing enabled and frames will arrive (a
        # connected camera, or a rehearsal playing a video in its place)
        # (separate from video recording so tracking works even if video recording is disabled)
        frames_coming = self._camera_manager.is_connected or self._rehearsal_feed
        if self._cv_processing_enabled and frames_coming:
            try:
                # Hand the operator-supplied bodypart names over before start()
                # so the keypoints CSV can label rows. Sourced from CVSettings
                # here rather than at the settings dialog so it holds however
                # the settings arrived — dialog, .glider load, or default.
                self._tracking_logger.set_keypoint_names(self._cv_processor.settings.keypoint_names)
                self._tracking_logger.set_identity_columns(self._cv_processor.identity_active)
                self._tracking_logger.set_frame_index_source(self._video_frame_index_source())
                # A new run starts with fresh tracker ids, background model and
                # zone state, not whatever the last animal left behind.
                self._cv_processor.reset(keep_identity=True)
                tracking_path = await self._tracking_logger.start(
                    experiment_name, session=self._session
                )
                logger.info(f"Tracking data to: {tracking_path}")
            except Exception as e:
                logger.error(f"Failed to start tracking logger: {e}")
                failures.append(f"tracking logger: {short_reason(e)}")

        if failures:
            raise RuntimeError(
                "Recording could not start, so the experiment was not started:\n"
                + "\n".join(failures)
            )
        if check_not_estopped is not None:
            check_not_estopped()

        # Reset prior-run timing so ``last_flow_duration_s`` is None until
        # this flow completes (callers can detect "still running" cleanly).
        self._flow_start_monotonic = None
        self._flow_end_monotonic = None
        self._flow_start_wall = None
        self._flow_end_wall = None

        self._session.state = SessionState.RUNNING
        # Zero the flow clock and open the timing log beside the event log.
        # Every timed node schedules against this start, and records its
        # scheduled vs. actual times into the log.
        event_path = self._event_logger.file_path if self._event_logger.is_recording else None
        timing_path = None
        if isinstance(event_path, Path):
            timing_path = event_path.with_name(
                event_path.name.replace("_events.csv", "_timing.csv")
            )
        flow_clock.begin_run(timing_path, experiment=self._session.metadata.name or "experiment")
        await self._flow_engine.start()
        # Capture the flow's logical start AFTER the engine is live —
        # i.e., the moment the StartExperiment node is about to be
        # scheduled. Anything that ran before this (recorder setup,
        # state transition, board init) is *pre*-flow and is correctly
        # excluded from the reported duration.
        self._flow_start_monotonic = time.monotonic()
        self._flow_start_wall = time.time()

        # Anchor the recorders' ``flow_elapsed_ms`` column and emit a
        # ``flow_marker`` row into the event log. Done immediately after
        # the monotonic capture so all three artifacts (event log,
        # tracking CSV, data CSV) reference the same wall-clock instant
        # as t=0 for the flow. Frames/samples captured during pre-flow
        # setup get an empty flow_elapsed_ms cell; everything from here
        # forward is flow-aligned.
        self._tracking_logger.set_flow_anchor(self._flow_start_wall)
        self._data_recorder.set_flow_anchor(self._flow_start_wall)
        self._event_logger.record_flow_marker("start")
        # Multi-box runs: every box starts with the run.
        for box in self._flow_engine.box_names():
            self._event_logger.record_flow_marker(f"start:{box}")
        for rec in self._box_recordings.values():
            rec.started_at = datetime.fromtimestamp(self._flow_start_wall)
            if rec.data_recorder is not None:
                rec.data_recorder.set_flow_anchor(self._flow_start_wall)
            if rec.event_logger is not None:
                rec.event_logger.record_flow_marker("start")

    @on_flow_loop
    async def stop_experiment(self) -> None:
        """Stop the running experiment and set all devices to safe state."""
        async with self._experiment_lock:
            await self._stop_experiment_locked()

    async def _stop_experiment_locked(self) -> None:
        """Internal stop implementation, called under _experiment_lock."""
        if self._session is None:
            return

        # Capture the flow's logical end NOW, before any teardown I/O.
        # The operator clicked STOP at this instant — that's the
        # truth-of-record for "how long did the experiment run."
        # Stopping recorders, draining cancellations, and driving
        # devices low all happen on the operator's clock; they're
        # post-flow and must not inflate the reported duration.
        if self._flow_start_monotonic is not None and self._flow_end_monotonic is None:
            self._flow_end_monotonic = time.monotonic()
            self._flow_end_wall = time.time()
            # Stamp the boundary into the event log before _stop_recorders
            # tears it down, so a stopped-by-operator run still has a
            # locatable end-of-flow marker for post-hoc analysis.
            self._event_logger.record_flow_marker("end")

        logger.info("Stopping experiment")
        self._session.state = SessionState.STOPPING
        await self._flow_engine.stop()
        await self._stop_recorders()

        # Set all devices to LOW/safe state for safety
        await self._set_all_devices_low()

        self._session.state = SessionState.READY

    async def _stop_recorders(self, mux: bool = True) -> None:
        """Stop all active recorders (data, audio, video, tracking).

        Args:
            mux: False skips muxing audio into the videos (e-stop path); the
                WAV is left beside them.
        """
        # Close the timing log and release the run's timer settings. The flow
        # has stopped on every path that gets here.
        try:
            flow_clock.end_run()
        except Exception as e:
            logger.error(f"Failed to close the flow timing log: {e}")

        # Multi-box sessions still open close first; their videos stop with
        # the run's below, and their manifests are written once those have.
        closing_boxes = await self._finish_all_boxes()

        # Stop audio recording first (need the WAV path for muxing)
        audio_path = None
        if self._audio_recorder.is_recording:
            try:
                audio_path = await self._audio_recorder.stop()
                logger.info(f"Audio saved to: {audio_path}")
            except Exception as e:
                logger.error(f"Failed to stop audio recording: {e}")

        # Stop the event logger BEFORE the data recorder so subscriptions
        # are torn down while boards/devices are still live; otherwise a
        # straggling input callback could try to write to a closed CSV.
        if self._event_logger.is_recording:
            try:
                event_path = await self._event_logger.stop()
                logger.info(f"Event log saved to: {event_path}")
            except Exception as e:
                logger.error(f"Failed to stop event logger: {e}")

        # Stop data recording
        if self._data_recorder.is_recording:
            try:
                file_path = await self._data_recorder.stop()
                logger.info(f"Recording saved to: {file_path}")
            except Exception as e:
                logger.error(f"Failed to stop recording: {e}")

        # Stop video recording and collect all video paths
        video_paths: list[Path] = []
        single_video: Path | None = None

        # Not gated on is_recording: that is False while PAUSED (and after a
        # writer error), which used to leave a paused-then-stopped run's video
        # unfinalized. stop() is a no-op on an idle recorder.
        try:
            multi_paths = await self._multi_video_recorder.stop()
            for cam_id, path in multi_paths.items():
                logger.info(f"Video {cam_id} saved to: {path}")
                video_paths.append(path)
            # Check for annotated video (only if this run recorded one)
            annotated = self._multi_video_recorder.annotated_file_path
            if multi_paths and annotated and annotated.exists():
                video_paths.append(annotated)
        except Exception as e:
            logger.error(f"Failed to stop multi-camera video recording: {e}")
        for rec in closing_boxes:
            rec.write_manifest()
        try:
            video_path = await self._video_recorder.stop()
            if video_path:
                logger.info(f"Video saved to: {video_path}")
                video_paths.append(video_path)
                single_video = Path(video_path)
                # Check for annotated video
                annotated = self._video_recorder.annotated_file_path
                if annotated and annotated.exists():
                    video_paths.append(annotated)
        except Exception as e:
            logger.error(f"Failed to stop video recording: {e}")

        # Mux audio into each video file
        if not mux and audio_path:
            logger.warning(f"Audio not muxed (emergency stop); kept at {audio_path}")
        elif audio_path and audio_path.exists() and video_paths:
            all_muxed = True
            for vpath in video_paths:
                try:
                    success = await mux_audio_video(vpath, audio_path)
                    if not success:
                        all_muxed = False
                except Exception as e:
                    logger.error(f"Failed to mux audio into {vpath}: {e}")
                    all_muxed = False

            # Only delete WAV if ALL muxes succeeded
            if all_muxed:
                try:
                    audio_path.unlink()
                    logger.info("Deleted intermediate audio WAV file")
                except OSError as e:
                    logger.error(f"Failed to delete WAV file: {e}")
            else:
                logger.warning(f"Some muxes failed — keeping {audio_path} for manual retry")

        # Stop tracking logger. in_session, not is_recording: a logger that
        # failed on write errors is no longer "recording" but its file is
        # still open and needs closing.
        if self._tracking_logger.in_session:
            try:
                # Pass the authoritative flow duration so the CSV footer's
                # ``# Duration (s)`` line reflects the flow's logical
                # duration, not recorder-start-to-recorder-stop wall-clock
                # (which includes pre-flow setup + post-flow teardown
                # latency — variable, and exactly the source of the
                # 10.11s / 10.43s drift the user reported).
                tracking_path = await self._tracking_logger.stop(
                    flow_duration_s=self.last_flow_duration_s
                )
                logger.info(f"Tracking data saved to: {tracking_path}")
                await self._export_identity(tracking_path, single_video)
            except Exception as e:
                logger.error(f"Failed to stop tracking logger: {e}")

    def _video_frame_index_source(self):
        """Capture timestamp -> raw-video frame index for this run, or None if no video.

        The tracking logger follows the camera the panel tracks: the single
        camera, or the multi-camera primary.
        """
        if self._video_recorder.state in ACTIVE_STATES:
            return self._video_recorder.frame_index_of
        multi = self._multi_video_recorder
        if multi.state in ACTIVE_STATES:
            primary = self._multi_camera_manager.primary_camera_id
            if primary is not None:
                return lambda ts: multi.frame_index_of(primary, ts)
        return None

    async def _export_identity(self, tracking_path: Path | None, video: Path | None) -> None:
        """Lay a live identity run out as Batch Pose files beside its video.

        Runs in a worker thread (it reads whole CSVs); never raises.
        """
        cv = self._cv_processor
        rec = self._video_recorder
        kp_path = self._tracking_logger.keypoints_file_path
        frame_ts = list(rec.frame_timestamps)
        if not (cv.identity_active and tracking_path and kp_path and video and video.exists()):
            return
        if not frame_ts:  # no frame was ever written
            return
        from glider.vision import identity_export

        s = cv.settings
        await asyncio.to_thread(
            identity_export.export_live_identity,
            tracking_path,
            kp_path,
            video,
            Path(s.model_path or "model"),
            [a["name"] for a in s.animals],
            s.keypoint_names,
            rec.fps,
            frame_ts,
        )

    async def _set_all_devices_low(self) -> None:
        """Set all output devices to LOW/off state for safety.

        In parallel, each bounded by ``DEVICE_IO_TIMEOUT_S`` inside
        ``shutdown_device``: one wedged device must not hang Stop (and the
        experiment lock) or delay the others reaching their safe state.
        """
        device_ids = list(self._hardware_manager.devices)
        if device_ids:
            await asyncio.gather(
                *(self._hardware_manager.shutdown_device(d) for d in device_ids),
                return_exceptions=True,
            )

    @on_flow_loop
    async def pause_experiment(self) -> None:
        """Pause the running experiment."""
        if self._session is None or self._session.state != SessionState.RUNNING:
            return

        logger.info("Pausing experiment")
        await self._flow_engine.pause()

        # Pause recorders so audio/video stay in sync
        if self._audio_recorder.is_recording:
            self._audio_recorder.pause()
        if self._video_recorder.is_recording:
            await self._video_recorder.pause()
        if self._multi_video_recorder.is_recording:
            await self._multi_video_recorder.pause()

        self._session.state = SessionState.PAUSED

    @on_flow_loop
    async def resume_experiment(self) -> None:
        """Resume a paused experiment."""
        if self._session is None or self._session.state != SessionState.PAUSED:
            return

        logger.info("Resuming experiment")
        await self._flow_engine.resume()

        # Resume recorders
        if self._audio_recorder.is_recording:
            self._audio_recorder.resume()
        if self._video_recorder.is_recording:
            await self._video_recorder.resume()
        if self._multi_video_recorder.is_recording:
            await self._multi_video_recorder.resume()

        self._session.state = SessionState.RUNNING

    @estop_entry
    async def emergency_stop(self) -> None:
        """
        Trigger emergency stop.

        Stops all hardware and flow execution immediately.
        """
        logger.warning("EMERGENCY STOP triggered!")
        self._estop_count += 1

        # Hardware FIRST: nothing below (node stop(), recorder finalize) may
        # delay or prevent outputs going safe. Each call is bounded.
        try:
            await self._hardware_manager.emergency_stop()
        finally:
            try:
                # stop() is a no-op when already STOPPED, and covers PAUSED.
                await self._flow_engine.stop()
                # Again: a node running between the first e-stop and its
                # cancellation may have re-driven an output.
                await self._hardware_manager.emergency_stop()
                # No ffmpeg mux on the e-stop path; the WAV is kept.
                await self._stop_recorders(mux=False)
            finally:
                if self._session:
                    self._session.state = SessionState.ERROR

    @on_flow_loop
    async def shutdown(self) -> None:
        """Shutdown the GLIDER core."""
        if self._shutting_down:
            return

        self._shutting_down = True
        logger.info("Shutting down GLIDER Core...")

        # Stop experiment if running or paused
        if self._session and self._session.state in (SessionState.RUNNING, SessionState.PAUSED):
            await self.stop_experiment()

        # Disconnect cameras
        if self._camera_manager.is_connected:
            self._camera_manager.disconnect()
            logger.info("Camera disconnected")

        # Shutdown multi-camera manager
        self._multi_camera_manager.shutdown()

        # Drain fire-and-forget tasks BEFORE tearing down the flow engine /
        # hardware manager: a flow-complete teardown scheduled just before
        # shutdown (_handle_flow_complete drives all devices to a safe LOW
        # state) must be allowed to finish rather than race the shutdown
        # teardown over the same state. Wait first — do NOT cancel first —
        # then cancel and await any stragglers (mirrors FlowEngine.stop()).
        if self._background_tasks:
            # Snapshot: done-callbacks mutate the live set.
            pending = set(self._background_tasks)
            _done, still_pending = await asyncio.wait(pending, timeout=5.0)
            for task in still_pending:
                logger.warning("Background task did not finish before shutdown; cancelling")
                task.cancel()
            if still_pending:
                await asyncio.gather(*still_pending, return_exceptions=True)

        # Shutdown flow engine
        await self._flow_engine.shutdown()

        # Shutdown hardware
        await self._hardware_manager.shutdown()

        # Unload plugins
        if self._plugin_manager:
            await self._plugin_manager.unload_all()

        self._initialized = False
        logger.info("GLIDER Core shutdown complete")

    def get_available_board_types(self) -> list[dict[str, Any]]:
        """Get list of available board types."""
        board_types = []
        for driver_name in self._hardware_manager.get_available_drivers():
            driver_class = self._hardware_manager.get_driver_class(driver_name)
            if driver_class:
                info = {
                    "driver": driver_name,
                    "name": driver_class.__name__,
                }
                # Add board subtypes if available
                if hasattr(driver_class, "BOARD_CONFIGS"):
                    info["subtypes"] = list(driver_class.BOARD_CONFIGS.keys())
                board_types.append(info)
        return board_types

    def get_available_device_types(self) -> list[str]:
        """Get list of available device types."""
        from glider.hal.base_device import DEVICE_REGISTRY

        return list(DEVICE_REGISTRY.keys())

    def get_available_node_types(self) -> list[str]:
        """Get list of available node types."""
        return self._flow_engine.get_available_nodes()


# Convenience function to create and initialize core
async def create_core() -> GliderCore:
    """Create and initialize a GliderCore instance."""
    core = GliderCore()
    await core.initialize()
    return core

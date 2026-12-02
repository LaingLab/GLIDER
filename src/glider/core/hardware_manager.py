"""
Hardware Manager - Manages the lifecycle of hardware connections.

Maintains the registry of active Board instances and handles
connection/disconnection, device initialization, and error recovery.
"""

import asyncio
import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from glider.core.flow_loop import call_on_flow_loop, estop_entry, wrap_public_coroutines
from glider.hal.base_board import BaseBoard, BoardConnectionState
from glider.hal.base_device import BaseDevice, create_device_from_dict
from glider.hal.pin_manager import PinConflictError, PinManager

# Upper bound on how long any single device.shutdown() / board.emergency_stop()
# / device.initialize() may block. A wedged serial / I2C / GPIO call must not
# stall the emergency-stop path: a heater that should be turned off cannot
# wait on the I/O retry timer for a *different* device to give up.
DEVICE_IO_TIMEOUT_S = 2.0

# How often the link supervisor asks each transport device to reconcile its
# link state. The disconnect callback is the primary signal; this is the
# backstop for the platforms that lose it, so it only has to be fast enough
# that a human does not notice the lag.
LINK_POLL_INTERVAL_S = 2.0

if TYPE_CHECKING:
    from glider.core.experiment_session import BoardConfig, DeviceConfig

logger = logging.getLogger(__name__)


class HardwareError(Exception):
    """Base exception for hardware errors."""

    pass


class BoardNotFoundError(HardwareError):
    """Raised when a referenced board is not found."""

    pass


class DeviceNotFoundError(HardwareError):
    """Raised when a referenced device is not found."""

    pass


class HardwareManager:
    """
    Manages the lifecycle of hardware connections.

    This sub-controller handles:
    - Board registration and driver loading
    - Connection management
    - Device initialization
    - Pin allocation tracking
    - Error recovery and reconnection
    """

    # Registry of available board drivers (intentionally class-level: shared across all
    # HardwareManager instances so that driver registration is global and persistent)
    _driver_registry: dict[str, type[BaseBoard]] = {}

    def __init__(self):
        """Initialize the hardware manager."""
        self._boards: dict[str, BaseBoard] = {}
        self._devices: dict[str, BaseDevice] = {}
        self._pin_managers: dict[str, PinManager] = {}
        self._error_callbacks: list[Callable[[str, Exception], None]] = []
        self._connection_callbacks: list[Callable[[str, BoardConnectionState], None]] = []
        self._device_connection_callbacks: list[Callable[[str, BoardConnectionState], None]] = []
        self._link_supervisor: asyncio.Task | None = None
        # Teardown of hardware dropped by clear(), retained so it is not GC'd.
        self._detached_teardowns: set[asyncio.Task] = set()
        # Notified with (device_id, device) when a device mutates its own
        # settings at runtime. Attached to every device this manager tracks.
        self._device_settings_callback: Callable[[str, BaseDevice], None] | None = None
        self._initialized = False

    def register_device_settings_callback(
        self, callback: Callable[[str, "BaseDevice"], None] | None
    ) -> None:
        """
        Listen for runtime settings mutations on any tracked device.

        GliderCore uses this to fold a change (e.g. an HX711 tare offset) back
        into the session so it persists and the unsaved-changes prompt fires.
        Applies to devices tracked after this call as well as existing ones.
        """
        self._device_settings_callback = callback
        for device_id, device in self._devices.items():
            self._wire_device_settings(device_id, device)

    def _wire_device_settings(self, device_id: str, device: "BaseDevice") -> None:
        """Point a device's settings-changed hook at our listener."""
        if self._device_settings_callback is None:
            device.set_settings_changed_callback(None)
            return
        callback = self._device_settings_callback
        device.set_settings_changed_callback(lambda dev, _id=device_id: callback(_id, dev))

    def _wire_device_link(self, device_id: str, device: "BaseDevice") -> None:
        """Point a device's link-state hook at our device channel."""
        device.set_link_state_callback(
            lambda dev, _id=device_id: self._notify_device_connection_change(_id, dev.link_state)
        )

    def _track_device(self, device_id: str, device: "BaseDevice") -> None:
        """Register a device and wire its settings-changed hook and its link-state hook.

        The single place devices enter ``_devices``, so no creation path can
        forget the hook.
        """
        self._devices[device_id] = device
        self._wire_device_settings(device_id, device)
        self._wire_device_link(device_id, device)

    @classmethod
    def register_driver(cls, name: str, driver_class: type[BaseBoard]) -> None:
        """
        Register a board driver.

        Args:
            name: Driver identifier (e.g., "arduino", "raspberry_pi")
            driver_class: Board class implementing BaseBoard
        """
        cls._driver_registry[name] = driver_class
        logger.debug(f"Registered driver: {name}")

    @classmethod
    def get_available_drivers(cls) -> list[str]:
        """Get list of available driver names."""
        return list(cls._driver_registry.keys())

    @classmethod
    def get_driver_class(cls, name: str) -> type[BaseBoard] | None:
        """Get a driver class by name."""
        return cls._driver_registry.get(name)

    @property
    def boards(self) -> dict[str, BaseBoard]:
        """Dictionary of active board instances."""
        return self._boards.copy()

    def is_any_board_connected(self) -> bool:
        """True if at least one registered board reports a live connection."""
        return any(board.is_connected for board in self._boards.values())

    def connected_board_description(self) -> str:
        """Human-readable label for the first connected board, or "" if none.

        Format is "<name> · <port>" when a port is available, otherwise just
        the board's name. Used by the Runner readiness strip.
        """
        for board in self._boards.values():
            if board.is_connected:
                return f"{board.name} · {board.port}" if board.port else board.name
        return ""

    @property
    def devices(self) -> dict[str, BaseDevice]:
        """Dictionary of active device instances."""
        return self._devices.copy()

    def get_board(self, board_id: str) -> BaseBoard | None:
        """Get a board by ID."""
        return self._boards.get(board_id)

    def get_device(self, device_id: str) -> BaseDevice | None:
        """Get a device by ID."""
        return self._devices.get(device_id)

    def get_pin_manager(self, board_id: str) -> PinManager | None:
        """Get the pin manager for a board."""
        return self._pin_managers.get(board_id)

    def on_error(self, callback: Callable[[str, Exception], None]) -> None:
        """Register callback for hardware errors."""
        self._error_callbacks.append(callback)

    def on_connection_change(self, callback: Callable[[str, BoardConnectionState], None]) -> None:
        """Register callback for connection state changes."""
        self._connection_callbacks.append(callback)

    def on_device_connection_change(
        self, callback: Callable[[str, BoardConnectionState], None]
    ) -> None:
        """Register a callback for *device* link state changes.

        The peripheral-level sibling of :meth:`on_connection_change`. A BLE
        board is the host adapter, which is "connected" from the moment bleak
        imports; only the device knows whether the peripheral is answering.
        """
        self._device_connection_callbacks.append(callback)

    def _notify_error(self, source: str, error: Exception) -> None:
        """Notify error callbacks."""
        for callback in self._error_callbacks:
            try:
                callback(source, error)
            except Exception as e:
                logger.error(f"Error callback failed: {e}")

    def _notify_connection_change(self, board_id: str, state: BoardConnectionState) -> None:
        """Notify connection state change callbacks."""
        for callback in self._connection_callbacks:
            try:
                callback(board_id, state)
            except Exception as e:
                logger.error(f"Connection callback failed: {e}")

    def _notify_device_connection_change(self, device_id: str, state: BoardConnectionState) -> None:
        """Notify device link-state callbacks."""
        for callback in self._device_connection_callbacks:
            try:
                callback(device_id, state)
            except Exception as e:
                logger.error(f"Device connection callback failed: {e}")

    async def create_board(self, config: "BoardConfig") -> BaseBoard:
        """Async wrapper kept for callers that already await it."""
        return self.build_board(config)

    def build_board(self, config: "BoardConfig") -> BaseBoard:
        """
        Create a board instance from configuration.

        Args:
            config: Board configuration

        Returns:
            Created board instance
        """
        driver_class = self._driver_registry.get(config.driver_type)
        if driver_class is None:
            raise HardwareError(f"Unknown driver type: {config.driver_type}")

        # Create board instance
        board = driver_class(
            port=config.port,
            auto_reconnect=config.auto_reconnect,
        )
        board._id = config.id

        # Apply board type if applicable
        if hasattr(board, "_board_type") and config.board_type:
            board._board_type = config.board_type
            if hasattr(board, "BOARD_CONFIGS"):
                board._board_config = board.BOARD_CONFIGS.get(
                    config.board_type, board._board_config
                )

        # Register error callback
        board.register_error_callback(lambda e: self._notify_error(config.id, e))

        # Register state change callback to propagate to listeners
        board.register_state_callback(
            lambda state, bid=config.id: self._notify_connection_change(bid, state)
        )
        board.register_reconnect_callback(
            lambda bid=config.id: self._reinitialize_board_devices(bid)
        )

        # Store board and create pin manager
        self._boards[config.id] = board
        self._pin_managers[config.id] = PinManager(board)

        logger.info(f"Created board: {board.name} (ID: {config.id})")
        return board

    async def connect_board(self, board_id: str) -> bool:
        """
        Connect to a board.

        Args:
            board_id: Board ID

        Returns:
            True if connected successfully
        """
        board = self._boards.get(board_id)
        if board is None:
            raise BoardNotFoundError(f"Board not found: {board_id}")

        logger.info(f"Connecting to board: {board_id}")
        was_connected = board.is_connected
        board._last_error = None  # so a failure here is not blamed on an old one
        success = await board.connect()
        if success and not was_connected:
            # A manual connect after a passive drop: the board reset, but its
            # devices still hold their pre-drop state. Callers then initialize
            # only the uninitialized ones, so these have to be redone here.
            await self._reinitialize_board_devices(board_id)

        self._notify_connection_change(board_id, board.state)
        # Every connect path comes through here, so this is the one place
        # that guarantees an unplug is noticed on an idle rig. Idempotent.
        self.start_link_supervisor()
        return success

    async def disconnect_board(self, board_id: str) -> None:
        """
        Disconnect from a board.

        Args:
            board_id: Board ID
        """
        board = self._boards.get(board_id)
        if board is None:
            return

        logger.info(f"Disconnecting board: {board_id}")

        # Shutdown all devices on this board first. Bounded per device
        # (mirrors emergency_stop): a wedged I/O call — e.g. a BLE shutdown
        # waiting on a hung peripheral — must not stall board teardown.
        devices_to_shutdown = [d for d in self._devices.values() if d.board.id == board_id]
        for device in devices_to_shutdown:
            try:
                await asyncio.wait_for(device.shutdown(), timeout=DEVICE_IO_TIMEOUT_S)
            except TimeoutError:
                logger.warning(
                    "Shutdown TIMED OUT after %.1fs for device %s; continuing teardown",
                    DEVICE_IO_TIMEOUT_S,
                    device.id,
                )
            except Exception as e:
                logger.warning(f"Error shutting down device {device.id}: {e}")

        await board.disconnect()
        self._notify_connection_change(board_id, board.state)

    async def remove_board(self, board_id: str) -> None:
        """
        Remove a board and its devices.

        Args:
            board_id: Board ID
        """
        await self.disconnect_board(board_id)

        # Remove all devices on this board
        device_ids_to_remove = [d.id for d in self._devices.values() if d.board.id == board_id]
        for device_id in device_ids_to_remove:
            del self._devices[device_id]

        # Remove pin manager and board
        self._pin_managers.pop(board_id, None)
        self._boards.pop(board_id, None)

        logger.info(f"Removed board: {board_id}")

    async def create_device(self, config: "DeviceConfig") -> BaseDevice:
        """Async wrapper kept for callers that already await it."""
        return self.build_device(config)

    def build_device(self, config: "DeviceConfig") -> BaseDevice:
        """
        Create a device instance from configuration.

        Args:
            config: Device configuration

        Returns:
            Created device instance
        """
        board = self._boards.get(config.board_id)
        if board is None:
            raise BoardNotFoundError(f"Board not found: {config.board_id}")

        pin_manager = self._pin_managers.get(config.board_id)

        # Create device data for factory
        device_data = {
            "id": config.id,
            "device_type": config.device_type,
            "name": config.name,
            "board_id": config.board_id,
            "config": {
                "pins": config.pins,
                # A COPY: from_dict stores this reference, so passing the
                # session's own dict would make the device and the session
                # share one object across the serialization boundary. The
                # save-time sync then compares that dict to itself, never
                # fires, and never marks the session dirty — so a runtime
                # tare would leave no unsaved-changes prompt and be lost on
                # exit.
                "settings": dict(config.settings),
            },
        }

        # Create device instance
        device = create_device_from_dict(device_data, board)

        # Validate configuration
        errors = device.validate_config()
        if errors:
            raise HardwareError(f"Device configuration errors: {errors}")

        # Allocate pins
        if pin_manager:
            try:
                pin_manager.allocate_device_pins(device)
            except PinConflictError as e:
                raise HardwareError(str(e)) from e

        self._track_device(config.id, device)
        logger.info(f"Created device: {device.name} (ID: {config.id})")
        return device

    async def initialize_device(self, device_id: str) -> None:
        """
        Initialize a device.

        Args:
            device_id: Device ID
        """
        device = self._devices.get(device_id)
        if device is None:
            raise DeviceNotFoundError(f"Device not found: {device_id}")

        if not device.board.is_connected:
            raise HardwareError(f"Board not connected: {device.board.id}")

        logger.info(f"Initializing device: {device_id}")
        await device.initialize()

    async def initialize_board_devices(self, board_id: str) -> dict[str, bool]:
        """Initialize every device on a board that is not initialized yet.

        Devices that already are are left alone. "Connect" on a board that was
        already connected used to re-run ``initialize()`` on all of them, which
        is not idempotent: GenericSerial opened a second reader thread on the
        same port, the stepper re-claimed (and lost) its GPIO handles, and every
        output was forced LOW in the middle of a run.

        Returns device_id -> success for the devices it tried.
        """
        results: dict[str, bool] = {}
        for device_id, device in list(self._devices.items()):
            if device.board.id != board_id or device.is_initialized:
                continue
            try:
                await self.initialize_device(device_id)
                results[device_id] = True
            except Exception as e:
                logger.warning(f"Failed to initialize device {device_id}: {e}")
                results[device_id] = False
        return results

    async def _reinitialize_board_devices(self, board_id: str) -> None:
        """Bring a board's devices back in line with hardware that just reset.

        Called after an auto-reconnect. The board lost every pin mode, and each
        device still believes its pre-drop state -- a DigitalOutput that was ON
        records ON while the pin reads LOW, and its next ``toggle`` sends LOW.
        ``shutdown()`` then ``initialize()`` is the one re-init every device
        supports (``initialize()`` alone is not idempotent for all of them), and
        it leaves outputs at their safe state with the device agreeing. Only
        devices that were initialized before the drop are touched; each step is
        bounded like the other teardown paths.
        """
        devices = [d for d in self._devices.values() if d.board.id == board_id and d.is_initialized]
        for device in devices:
            logger.info("Re-initializing device %s after board %s reconnected", device.id, board_id)
            try:
                await asyncio.wait_for(device.shutdown(), timeout=DEVICE_IO_TIMEOUT_S)
            except Exception as e:  # noqa: BLE001 - the pin is about to be reconfigured anyway
                logger.warning("Shutdown before re-init failed for device %s: %r", device.id, e)
            try:
                await asyncio.wait_for(device.initialize(), timeout=DEVICE_IO_TIMEOUT_S)
            except Exception as e:  # noqa: BLE001 - one bad device, not the sweep
                logger.error("Re-init after reconnect failed for device %s: %r", device.id, e)
                self._notify_error(board_id, e)

    async def shutdown_device(self, device_id: str) -> None:
        """
        Shutdown a device safely.

        Args:
            device_id: Device ID
        """
        device = self._devices.get(device_id)
        if device is None:
            return

        logger.info(f"Shutting down device: {device_id}")
        try:
            # Bounded (mirrors emergency_stop): a wedged I/O call must not
            # hang the caller's teardown sequence.
            await asyncio.wait_for(device.shutdown(), timeout=DEVICE_IO_TIMEOUT_S)
        except TimeoutError:
            logger.warning(
                "Shutdown TIMED OUT after %.1fs for device %s; continuing teardown",
                DEVICE_IO_TIMEOUT_S,
                device_id,
            )
        except Exception as e:
            logger.error(f"Error shutting down device {device_id}: {e}")

    async def remove_device(self, device_id: str) -> None:
        """
        Remove a device.

        Args:
            device_id: Device ID
        """
        device = self._devices.get(device_id)
        if device is None:
            return

        # Shutdown device
        await self.shutdown_device(device_id)

        # Release pins
        pin_manager = self._pin_managers.get(device.board.id)
        if pin_manager:
            pin_manager.release_device_pins(device_id)

        del self._devices[device_id]
        logger.info(f"Removed device: {device_id}")

    def add_board(self, board_id: str, driver_type: str, port: str | None = None, **kwargs) -> None:
        """
        Add a board to the manager (simplified API).

        Args:
            board_id: Unique board identifier
            driver_type: Driver type (e.g., "telemetrix", "pigpio")
            port: Serial port (for Arduino)
            **kwargs: Additional board settings
        """
        driver_class = self._driver_registry.get(driver_type)
        if driver_class is None:
            # Try alternate names
            alt_names = {"telemetrix": "arduino", "pigpio": "raspberry_pi"}
            driver_class = self._driver_registry.get(alt_names.get(driver_type, ""))

        if driver_class is None:
            raise HardwareError(
                f"Unknown driver type: {driver_type}. Available: {list(self._driver_registry.keys())}"
            )

        # Create board instance
        board = driver_class(port=port, **kwargs)
        board._id = board_id

        # Register error callback
        board.register_error_callback(lambda e: self._notify_error(board_id, e))
        board.register_reconnect_callback(lambda: self._reinitialize_board_devices(board_id))

        # Store board and create pin manager
        self._boards[board_id] = board
        self._pin_managers[board_id] = PinManager(board)

        logger.info(f"Added board: {board_id} (type: {driver_type})")

    def add_device(
        self,
        device_id: str,
        device_type: str,
        board_id: str,
        pin: int,
        name: str | None = None,
        pin_name: str | None = None,
        settings: dict[str, Any] | None = None,
        **kwargs,
    ) -> None:
        """
        Add a device to the manager (simplified API).

        Args:
            device_id: Unique device identifier
            device_type: Device type (e.g., "DigitalOutput", "AnalogInput")
            board_id: ID of the board this device is on
            pin: Pin number
            name: Optional display name
            pin_name: Name for the pin (e.g., "output", "input", "signal")
            settings: Device settings as a dict — see add_device_multi_pin.
            **kwargs: Additional device settings, merged over ``settings``.
        """
        board = self._boards.get(board_id)
        if board is None:
            raise BoardNotFoundError(f"Board not found: {board_id}")

        # Determine pin name based on device type if not provided
        if pin_name is None:
            pin_name_map = {
                "DigitalOutput": "output",
                "DigitalInput": "input",
                "AnalogInput": "input",
                "PWMOutput": "output",
                "Servo": "signal",
            }
            pin_name = pin_name_map.get(device_type, "pin")

        # Create device data for factory
        device_data = {
            "id": device_id,
            "device_type": device_type,
            "name": name or device_id,
            "board_id": board_id,
            "config": {
                "pins": {pin_name: pin},
                "settings": {**(settings or {}), **kwargs},
            },
        }

        # Create device instance
        device = create_device_from_dict(device_data, board)

        # Store pins list for the tree view
        device._pins = [pin]

        # Allocate pins
        pin_manager = self._pin_managers.get(board_id)
        if pin_manager:
            try:
                pin_manager.allocate_device_pins(device)
            except PinConflictError as e:
                raise HardwareError(str(e)) from e

        self._track_device(device_id, device)
        logger.info(f"Added device: {device_id} (type: {device_type}, pin: {pin})")

    def add_device_multi_pin(
        self,
        device_id: str,
        device_type: str,
        board_id: str,
        pins: dict[str, int],
        name: str | None = None,
        settings: dict[str, Any] | None = None,
        **kwargs,
    ) -> None:
        """
        Add a device with multiple pins to the manager.

        Args:
            device_id: Unique device identifier
            device_type: Device type (e.g., "MotorGovernor")
            board_id: ID of the board this device is on
            pins: Dictionary mapping pin names to pin numbers
            name: Optional display name
            settings: Device settings as a dict. Prefer this over ``**kwargs``:
                a device whose settings include a key that collides with a
                parameter here -- ``name``, which BLE devices use for the
                advertised local name -- cannot be passed by splatting.
            **kwargs: Additional device settings, merged over ``settings``.
        """
        board = self._boards.get(board_id)
        if board is None:
            raise BoardNotFoundError(f"Board not found: {board_id}")

        device_settings = {**(settings or {}), **kwargs}

        # Create device data for factory
        device_data = {
            "id": device_id,
            "device_type": device_type,
            "name": name or device_id,
            "board_id": board_id,
            "config": {
                "pins": pins,
                "settings": device_settings,
            },
        }

        # Create device instance
        device = create_device_from_dict(device_data, board)

        # Store pins list for the tree view
        device._pins = list(pins.values())

        # Allocate pins
        pin_manager = self._pin_managers.get(board_id)
        if pin_manager:
            try:
                pin_manager.allocate_device_pins(device)
            except PinConflictError as e:
                raise HardwareError(str(e)) from e

        self._track_device(device_id, device)
        if pins:
            detail = ", ".join(f"{k}={v}" for k, v in pins.items())
            logger.info(f"Added device: {device_id} (type: {device_type}, pins: {detail})")
        elif device_settings:
            detail = ", ".join(f"{k}={v}" for k, v in device_settings.items())
            logger.info(f"Added device: {device_id} (type: {device_type}, {detail})")
        else:
            logger.info(f"Added device: {device_id} (type: {device_type})")

    def clear(self) -> None:
        """Forget all boards and devices, and release any that are connected.

        Synchronous because File > New/Open call it from Qt slots, so the
        release -- safe state for each device, then disconnect -- runs as a
        background task. Without it the old serial/telemetrix handles stayed
        open with outputs energised, and the next file's board could not open
        the same port.
        """
        live_boards = [b for b in self._boards.values() if b.is_connected]
        live_devices = [d for d in self._devices.values() if d.board in live_boards]
        self._devices.clear()
        self._boards.clear()
        self._pin_managers.clear()
        logger.info("Cleared all hardware")
        if not live_boards:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            logger.warning(
                "clear() dropped %d connected board(s) with no event loop to release them",
                len(live_boards),
            )
            return
        task = loop.create_task(self._release_detached(live_devices, live_boards))
        self._detached_teardowns.add(task)
        task.add_done_callback(self._detached_teardowns.discard)

    @staticmethod
    async def _release_detached(devices: list[BaseDevice], boards: list[BaseBoard]) -> None:
        """Drive dropped devices safe, then disconnect their boards. Bounded."""

        async def bounded(coro, what: str) -> None:
            try:
                await asyncio.wait_for(coro, timeout=DEVICE_IO_TIMEOUT_S)
            except Exception as e:  # noqa: BLE001 - one bad device, not the sweep
                logger.warning("Releasing %s failed: %r", what, e)

        await asyncio.gather(*(bounded(d.shutdown(), f"device {d.id}") for d in devices))
        await asyncio.gather(*(bounded(b.disconnect(), f"board {b.id}") for b in boards))

    async def connect_all(self) -> dict[str, bool]:
        """
        Connect to all boards.

        Returns:
            Dictionary of board_id -> success
        """
        results = {}
        for board_id in self._boards:
            try:
                results[board_id] = await self.connect_board(board_id)
            except Exception as e:
                logger.error(f"Failed to connect board {board_id}: {e}")
                results[board_id] = False
        return results

    async def initialize_all_devices(self) -> dict[str, bool]:
        """
        Initialize all devices.

        Returns:
            Dictionary of device_id -> success
        """
        results = {}
        for device_id, device in list(self._devices.items()):
            if device.is_initialized:
                # Already up: re-running initialize() is not idempotent for
                # every device (see initialize_board_devices).
                results[device_id] = True
                continue
            try:
                await self.initialize_device(device_id)
                results[device_id] = True
            except Exception as e:
                logger.error(f"Failed to initialize device {device_id}: {e}")
                results[device_id] = False
        return results

    @estop_entry
    async def emergency_stop(self) -> None:
        """
        Trigger emergency stop on all hardware.

        Drives every output device to its safe state and invokes each
        board's emergency_stop in parallel, bounded by ``DEVICE_IO_TIMEOUT_S``
        per call. A single hung device or board cannot block the rest of
        the sequence — the whole point of e-stop is that it completes
        promptly even when hardware is misbehaving.
        """
        logger.warning("EMERGENCY STOP triggered!")

        async def _safe_shutdown(device: BaseDevice) -> None:
            try:
                await asyncio.wait_for(device.shutdown(), timeout=DEVICE_IO_TIMEOUT_S)
            except TimeoutError:
                logger.error(
                    "Emergency shutdown TIMED OUT after %.1fs for device %s",
                    DEVICE_IO_TIMEOUT_S,
                    device.id,
                )
            except Exception as e:
                logger.error(f"Emergency shutdown error for device {device.id}: {e}")

        async def _safe_board_estop(board: BaseBoard) -> None:
            try:
                await asyncio.wait_for(board.emergency_stop(), timeout=DEVICE_IO_TIMEOUT_S)
            except TimeoutError:
                logger.error(
                    "Emergency stop TIMED OUT after %.1fs for board %s",
                    DEVICE_IO_TIMEOUT_S,
                    board.id,
                )
            except Exception as e:
                logger.error(f"Emergency stop error for board {board.id}: {e}")

        # Snapshot the device/board lists so concurrent add/remove during
        # an e-stop doesn't break iteration.
        devices = list(self._devices.values())
        boards = list(self._boards.values())

        # Devices first (drive outputs LOW), then boards (driver-level reset).
        # Parallel within each phase — one stuck device must not block another.
        if devices:
            await asyncio.gather(*(_safe_shutdown(d) for d in devices), return_exceptions=True)
        if boards:
            await asyncio.gather(*(_safe_board_estop(b) for b in boards), return_exceptions=True)

    async def disconnect_all(self) -> None:
        """Disconnect from all boards."""
        for board_id in list(self._boards.keys()):
            await self.disconnect_board(board_id)

    # --- device link supervision ---

    async def poll_device_links(self) -> None:
        """Ask every link-owning device to reconcile its state once.

        Skips devices whose ``link_state`` is derived: there is nothing to
        reconcile, and polling them would be pure overhead on every rig with
        GPIO on it. One device's failure never stops the sweep.
        """
        for device_id, device in list(self._devices.items()):
            # owns_link is inside the try with poll_link: it is a property, and
            # on a plugin device it is arbitrary code. One raising there used to
            # abort the whole sweep -- and, unguarded above, the supervisor task
            # with it, ending link supervision for the session in silence.
            try:
                if not device.owns_link:
                    continue
                await device.poll_link()
            except Exception as e:  # noqa: BLE001 - one bad device, not a sweep
                logger.debug("Link poll failed for device %s: %s", device_id, e)

    def poll_board_links(self) -> None:
        """Read every board's ``is_connected`` once.

        TelemetrixBoard only notices an unplugged Arduino when ``is_connected``
        is read (the serial reader task has died); until then it reported
        CONNECTED forever on an idle rig. Reading it fires the state change.
        """
        for board_id, board in list(self._boards.items()):
            try:
                board.is_connected  # noqa: B018 - the read is the poll
            except Exception as e:  # noqa: BLE001 - one bad board, not a sweep
                logger.debug("Link poll failed for board %s: %s", board_id, e)

    @call_on_flow_loop
    def start_link_supervisor(self) -> None:
        """Begin polling device links on a timer. Idempotent.

        A no-op when there is no running event loop: MainWindow builds its
        signal wiring in __init__, before qasync starts the loop, and the
        hardware-connect path starts the supervisor again once there is one.
        The loop is checked before the coroutine is built rather than after,
        because a coroutine constructed for a create_task that then raises is
        never awaited and warns at GC.
        """
        if self._link_supervisor is not None and not self._link_supervisor.done():
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            logger.debug("Link supervisor not started: no running event loop")
            return
        from glider.core.async_utils import log_task_exception

        self._link_supervisor = asyncio.create_task(self._link_supervisor_loop())
        # Nothing awaits the supervisor, so without this a crash in it surfaces
        # only as a "Task exception was never retrieved" warning at GC -- and
        # the poll backstop is the mechanism that catches the disconnect
        # callbacks CoreBluetooth and WinRT drop, so its death has to be loud.
        self._link_supervisor.add_done_callback(log_task_exception)

    async def _link_supervisor_loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(LINK_POLL_INTERVAL_S)
            except asyncio.CancelledError:
                return
            try:
                self.poll_board_links()
                await self.poll_device_links()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - one bad sweep, not the supervisor
                # A sweep that raises must not end supervision for the session:
                # "GLIDER says connected when it isn't" is reproducible without
                # this poll, so it has to keep running.
                logger.exception("Device link poll sweep failed; supervision continues")

    async def stop_link_supervisor(self) -> None:
        """Cancel the supervisor and wait for it. Safe when never started."""
        task = self._link_supervisor
        self._link_supervisor = None
        if task is None or task.done():
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass  # expected: we just cancelled it

    async def shutdown(self) -> None:
        """Shutdown the hardware manager."""
        logger.info("Shutting down hardware manager")
        await self.stop_link_supervisor()
        await self.emergency_stop()
        await self.disconnect_all()
        self._boards.clear()
        self._devices.clear()
        self._pin_managers.clear()


# Register built-in drivers
def _register_builtin_drivers():
    """Register the built-in board drivers."""
    try:
        from glider.hal.boards.telemetrix_board import TelemetrixBoard

        HardwareManager.register_driver("arduino", TelemetrixBoard)
    except ImportError:
        logger.warning("TelemetrixBoard driver not available")

    try:
        from glider.hal.boards.pi_gpio_board import PiGPIOBoard

        HardwareManager.register_driver("raspberry_pi", PiGPIOBoard)
    except ImportError:
        logger.warning("PiGPIOBoard driver not available")

    try:
        from glider.hal.boards.ble_board import BLEBoard

        HardwareManager.register_driver("bluetooth", BLEBoard)
    except ImportError:
        logger.warning("BLEBoard driver not available")

    try:
        from glider.hal.boards.serial_board import SerialBoard

        HardwareManager.register_driver("serial", SerialBoard)
    except ImportError:
        logger.warning("SerialBoard driver not available")

    # A simulated board: every write is logged and lands in the event log, but
    # nothing is driven. The no-hardware demo (glider.demo) runs on it, and an
    # experiment saved with it has to open again, so it is a real driver.
    from glider.hal.mock_board import MockBoard

    HardwareManager.register_driver("mock", MockBoard)


_register_builtin_drivers()


# Every public coroutine runs on the flow loop when it is on (core/flow_loop.py).
wrap_public_coroutines(HardwareManager)

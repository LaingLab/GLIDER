"""Full-featured generic BLE peripheral device.

Talks to any Bluetooth LE peripheral by address (or advertised name) and one or
more GATT characteristic UUIDs, without a dedicated class per gadget. Extends
what ``BLEWriteDevice`` does (write one characteristic) with the two halves it
lacks:

- **read**: read a value characteristic on demand (``read`` action).
- **notify/subscribe**: most BLE sensors *push* data via GATT notifications;
  when ``notify`` is enabled this device subscribes on connect and caches the
  latest decoded value, so ``read``/``get_state`` never block and the
  DataRecorder can log a free-running BLE sensor at its own interval (same
  cached-``get_state`` pattern as HX711Device / GenericSerialDevice).

Cross-platform via bleak (Windows WinRT, macOS CoreBluetooth, Linux BlueZ).

**Address portability (Mac ↔ Windows).** CoreBluetooth (macOS) hides the real
MAC and hands out a *per-host* UUID, while Windows/Linux expose the MAC. A
``.glider`` file with a hardcoded address is therefore NOT portable across
machines. To survive that, set ``name`` (the advertised local name): when
``address`` is blank the device resolves the current host's address by scanning
for that name at connect time, so the same file works on every OS.

``BLEWriteDevice`` (``device_type == "BLEWrite"``) is retained unchanged for
existing files; this device (``"BLE"``) is the superset for new work.
"""

import asyncio
import itertools
import logging
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from glider.hal.base_board import ConnectionState
from glider.hal.base_device import BaseDevice, DeviceConfig

if TYPE_CHECKING:
    from glider.hal.base_board import BaseBoard

logger = logging.getLogger(__name__)

# A cached notification older than this is not a reading (mirrors HX711/serial).
MAX_SAMPLE_AGE_S = 5.0
# How long a ``read`` on a notify device waits for the first push before failing.
READ_WAIT_S = 2.0
# Discovery scan timeout when resolving an address from an advertised name.
RESOLVE_SCAN_S = 8.0

_VALUE_FORMATS = ("text", "int", "int_be", "hex", "bytes")


class BLEDevice(BaseDevice):
    """A BLE peripheral: write / read / subscribe across named characteristics.

    Settings:
    - address: peripheral address (MAC on Windows/Linux, UUID on macOS). Leave
        blank and set ``name`` for cross-host portability.
    - name: advertised local name; used to resolve ``address`` when it is blank.
    - service_uuid: optional service UUID (reference / future filtering).
    - write_char_uuid: characteristic for the ``write`` action.
    - read_char_uuid: characteristic for the ``read`` action (and notify).
    - notify: subscribe to ``read_char_uuid`` notifications on connect (default
        False). When True, ``read``/``get_state`` return the latest push.
    - value_format: how to decode read/notify bytes -- one of "text" (default),
        "int" (unsigned LE), "int_be" (unsigned BE), "hex", "bytes".
    - encoding: text codec for write commands and "text" decoding (default utf-8).
    - write_response: acknowledged write when the characteristic supports both
        modes (default False).
    """

    SETTINGS_SCHEMA = [
        {
            "key": "address",
            "label": "Address / UUID",
            "type": "str",
            "default": "",
            "help": "MAC (Windows/Linux) or UUID (macOS). Leave blank and set Name for portability.",
        },
        {
            "key": "name",
            "label": "Advertised name",
            "type": "str",
            "default": "",
            "help": "Resolve the address by scanning for this name when Address is blank.",
        },
        {
            "key": "read_char_uuid",
            "label": "Read/Notify characteristic",
            "type": "str",
            "default": "",
        },
        {"key": "write_char_uuid", "label": "Write characteristic", "type": "str", "default": ""},
        {
            "key": "notify",
            "label": "Subscribe (stream notifications)",
            "type": "bool",
            "default": False,
            "help": "Push-based sensors: subscribe on connect and record each notification.",
        },
        {
            "key": "value_format",
            "label": "Value format",
            "type": "enum",
            "default": "text",
            "choices": [
                ["text", "Text"],
                ["int", "Integer (LE)"],
                ["int_be", "Integer (BE)"],
                ["hex", "Hex string"],
                ["bytes", "Raw bytes"],
            ],
        },
        {"key": "service_uuid", "label": "Service UUID (optional)", "type": "str", "default": ""},
        {"key": "encoding", "label": "Encoding", "type": "str", "default": "utf-8"},
        {"key": "write_response", "label": "Acknowledged write", "type": "bool", "default": False},
    ]

    def __init__(self, board: "BaseBoard", config: DeviceConfig, name: str | None = None):
        super().__init__(board, config, name)
        self._resolved_address: str | None = None
        # True once the advertised name has been heard on this host, which is
        # what makes looking for it first on a reconnect worth the scan.
        self._name_seen = False
        self._apply_setting_caches(config.settings)  # validates; sets the caches

        self._client = None  # BleakClient, created in initialize()
        self._lock = asyncio.Lock()  # serialize connect/write/read
        # Latest notification as (decoded_value, perf_counter_ts). bleak fires
        # the notify handler on the event loop, so a plain attribute is safe --
        # no thread lock needed (unlike the serial/HX711 sampler threads).
        self._latest: tuple[Any, float] | None = None
        # The tracked link. Unlike the BaseDevice default this is stored, not
        # derived: the board here is the host adapter, which is "connected"
        # from the moment bleak imports and knows nothing about whether this
        # peripheral is actually answering.
        self._link = ConnectionState.DISCONNECTED
        self._reconnect_task: asyncio.Task | None = None
        # Bumped by every shutdown(). A connect that began before the bump has
        # outlived the shutdown that was meant to end it -- see _ensure_connected.
        self._epoch = 0

    def _apply_setting_caches(self, s: dict[str, Any]) -> None:
        """Set the settings-derived cache attributes (validates value_format first,
        before mutating anything, so a rejected edit leaves the caches untouched)."""
        value_format = str(s.get("value_format", "text"))
        if value_format not in _VALUE_FORMATS:
            raise ValueError(f"value_format must be one of {_VALUE_FORMATS}, got {value_format!r}")
        self._address = str(s.get("address", "")).strip()
        self._adv_name = str(s.get("name", "")).strip()
        self._service_uuid = str(s.get("service_uuid", "")).strip() or None
        self._write_char = str(s.get("write_char_uuid", "")).strip()
        self._read_char = str(s.get("read_char_uuid", "")).strip()
        self._notify = bool(s.get("notify", False))
        self._value_format = value_format
        self._encoding = s.get("encoding", "utf-8")
        self._write_response = bool(s.get("write_response", False))
        self._resolved_address = None  # re-resolve the address on next connect

    def apply_settings(self, settings: dict[str, Any]) -> None:
        """Adopt edited settings (validated first).

        BLE settings are connection/subscription/decode parameters; re-resolving
        the address or re-subscribing can't be done safely under a live link, so
        while the device is initialized the edit is only recorded to
        ``config.settings`` (for the saved file) and takes effect on the next
        initialize(). Before init, the caches are refreshed immediately. This is
        the drift guard ``BLEWriteDevice`` and the other transport devices carry.
        """
        merged = {**self._config.settings, **settings}
        if self._initialized:
            if str(merged.get("value_format", "text")) not in _VALUE_FORMATS:
                raise ValueError("value_format is invalid")
            self._config.settings.update(settings)
            logger.info("BLE %s: settings saved; reconnect to apply", self._name)
            return
        self._apply_setting_caches(merged)  # validates before mutating
        self._config.settings.update(settings)

    # --- identity ---

    @property
    def device_type(self) -> str:
        return "BLE"

    @property
    def required_pins(self) -> list[str]:
        return []

    @property
    def address(self) -> str:
        """Configured peripheral address (may be blank if resolved by name)."""
        return self._address

    @property
    def is_streaming(self) -> bool:
        """Whether the device subscribes to notifications."""
        return self._notify

    @property
    def owns_link(self) -> bool:
        return True

    @property
    def link_state(self) -> ConnectionState:
        return self._link

    def _set_link(self, state: ConnectionState) -> None:
        """Move the tracked link state, notifying only on a real change.

        The no-change guard is what lets the supervisor poll every two
        seconds forever without repainting the GUI on every tick.
        """
        if state is self._link:
            return
        self._link = state
        logger.info("BLE %s: link -> %s", self._name, state.name.lower())
        self._notify_link_state()

    def _on_disconnected(self, client: Any) -> None:
        """bleak's disconnect callback: the peripheral went away.

        Called on the event loop. Ignores a client we have already replaced --
        an old client's teardown fires this too, and acting on it would report
        a live link as dead.
        """
        if client is not self._client:
            return
        self._set_link(ConnectionState.DISCONNECTED)
        self._start_reconnect()

    async def poll_link(self) -> None:
        """Reconcile against ``client.is_connected``.

        The backstop for a disconnect callback that never fired, which
        CoreBluetooth and WinRT both do often enough to be the reported
        symptom rather than an edge case.
        """
        if not self._initialized:
            return
        client = self._client
        live = client is not None and client.is_connected
        # CONNECTED is the ordinary case this backstop exists for (a missed
        # disconnected_callback). DISCONNECTED is also included to close a lost-wakeup:
        # if the peripheral drops again while _reconnect_loop is mid-await inside
        # _on_reconnected(), _on_disconnected() sets DISCONNECTED but _start_reconnect()
        # no-ops because the loop task is still (briefly) alive; the loop then returns
        # and its `finally` clears the task handle, leaving the device resting at
        # DISCONNECTED with nothing left to retry it. Re-arming from a resting
        # DISCONNECTED here closes that gap. RECONNECTING is included for the same
        # reason one step earlier: _start_reconnect() publishes RECONNECTING *before*
        # create_task, so a create_task that never took -- or a loop task that has
        # since returned -- leaves the device wearing the word with nothing behind it,
        # and _start_reconnect() already no-ops while a task really is alive, which
        # makes re-arming from here strictly safe. ERROR is deliberately excluded: it
        # is the bounded loop's own terminal give-up state, and this must not undo it.
        if not live and self._link in (
            ConnectionState.CONNECTED,
            ConnectionState.DISCONNECTED,
            ConnectionState.RECONNECTING,
        ):
            # RECONNECTING is re-armed but never re-announced. _start_reconnect()
            # no-ops while a loop task is alive, so moving a device that is
            # already retrying to DISCONNECTED first would leave the readouts a
            # step behind the truth and flicker them on every poll; when the task
            # is *not* alive (a create_task that never took, or a loop that
            # returned after a drop landed mid-hook) the call below starts a
            # fresh one and the state is already the right word for it.
            if self._link is not ConnectionState.RECONNECTING:
                self._set_link(ConnectionState.DISCONNECTED)
            self._start_reconnect()

    # --- reconnect ---

    #: Backoff base, doubling per attempt after an immediate first try. Much
    #: tighter than BaseBoard._attempt_reconnect on purpose: a peripheral worn
    #: by an animal drops for a second at a time, mid-run, and every second
    #: spent waiting is a second of stimulus the animal did not get. A failed
    #: attempt is itself a scan of several seconds, so this cannot hammer the
    #: adapter.
    RECONNECT_BASE_S: float = 0.5
    RECONNECT_MAX_BACKOFF_S: float = 2.0
    #: None = keep trying for as long as the device is initialized. A limit
    #: gave up mid-experiment and left the device dead until someone noticed.
    MAX_RECONNECT_ATTEMPTS: int | None = None

    def _backoff_for(self, attempt: int) -> float:
        """Seconds to wait before ``attempt`` (0-based): 0, 0.5, 1, 2, 2, 2…"""
        if attempt == 0:
            return 0.0
        # Exponent capped so an endless retry never overflows the float.
        doubling = 2 ** min(attempt - 1, 30)
        return min(self.RECONNECT_BASE_S * doubling, self.RECONNECT_MAX_BACKOFF_S)

    async def _on_reconnected(self) -> None:
        """Hook: the link is back up and any subscription has been restored.

        A no-op for a generic peripheral, which has no state worth asserting
        on reconnect. Overridden by devices that do -- a stimulator that runs
        its pattern in firmware came back mid-train, and this is the first
        chance anyone has had to stop it.

        Called with the device lock RELEASED, because an override will want to
        write, and ``write()`` takes that lock. Called only when the supervised
        loop is the actor that brought the link back -- never on ``_with_retry``'s
        reconnect-inside-a-write, and not when the loop finds that a write's
        in-band retry already repaired the link while it was in its backoff. In
        both of those cases the caller's own command is what is on the wire, and
        an ``off`` here would cancel it.
        """
        return None

    def _start_reconnect(self) -> None:
        """Begin retrying, unless a retry is already running or we are down.

        Safe to call from a bleak callback: it only schedules.
        """
        if not self._initialized:
            return
        if self._reconnect_task is not None and not self._reconnect_task.done():
            return
        from glider.core.async_utils import log_task_exception

        self._set_link(ConnectionState.RECONNECTING)
        self._reconnect_task = asyncio.create_task(self._reconnect_loop())
        # Nothing ever awaits this task, so without the done-callback a bug in
        # the loop surfaces only as a "Task exception was never retrieved"
        # warning at GC, with no name attached to it. Same treatment as
        # BaseBoard.start_reconnect.
        self._reconnect_task.add_done_callback(log_task_exception)

    async def _reconnect_loop(self) -> None:
        """Retry at once, then on a short backoff, until the link is back.

        Only a finite ``MAX_RECONNECT_ATTEMPTS`` gives up into ERROR. Clears
        the task handle in ``finally``, as BaseBoard._attempt_reconnect does, so
        a later drop can start a fresh one.
        """
        limit = self.MAX_RECONNECT_ATTEMPTS
        attempts = itertools.count() if limit is None else range(limit)
        started = time.perf_counter()
        try:
            for attempt in attempts:
                try:
                    await asyncio.sleep(self._backoff_for(attempt))
                except asyncio.CancelledError:
                    return
                if not self._initialized:
                    return
                try:
                    async with self._lock:
                        if not self._initialized:
                            return
                        if self._client is not None and self._client.is_connected:
                            # A caller's own write beat us to it. Both recovery
                            # paths arm on one drop -- bleak's callback starts
                            # this loop, and an in-flight write()/read() repairs
                            # the link in-band via _with_retry -- and rebuilding
                            # here would drop a *working* client on the floor
                            # without disconnecting it, leaving an orphan that
                            # still holds the peripheral, and then run
                            # _on_reconnected(), which for a stimulator writes
                            # 'off' over the train the operator just started.
                            #
                            # ORDERING: this rests on one invariant -- a client
                            # sitting in self._client is either subscribed or
                            # about to be discarded. Three places keep it:
                            # initialize() and this loop subscribe the client
                            # they build, _with_retry goes through
                            # _ensure_ready(), and every path that fails to
                            # subscribe clears self._client on its way out.
                            # "Connected" alone would not do -- a client with no
                            # start_notify on it is up but deaf, and publishing
                            # CONNECTED for one strands a notify device exactly
                            # the way the missing resubscribe used to, somewhere
                            # poll_link cannot reach it. If any of the three
                            # stops holding, this early return goes with it.
                            #
                            # A link that dies again immediately after this return
                            # is picked up by poll_link()'s backstop, the same as
                            # one that dies mid-hook.
                            self._set_link(ConnectionState.CONNECTED)
                            return
                        self._client = None
                        await self._look_for_name_first()
                        await self._ensure_connected()
                        # _ensure_connected() publishes CONNECTED itself the moment the
                        # socket is up, but the required order is subscribe-then-publish:
                        # revert to RECONNECTING here so the explicit _set_link(CONNECTED)
                        # below -- after _resubscribe() -- is the transition that actually
                        # announces the device usable, with any subscription already live.
                        # No await happens between _ensure_connected() returning and this
                        # line, so nothing else can observe the transient CONNECTED it
                        # published.
                        self._set_link(ConnectionState.RECONNECTING)
                        await self._resubscribe()
                except asyncio.CancelledError:
                    raise
                except Exception as e:  # noqa: BLE001 - retried, then reported
                    # Drop the client whatever failed, because _ensure_connected
                    # may well have succeeded and _resubscribe then raised --
                    # which leaves a connected-but-deaf client sitting in
                    # self._client. The early-out at the top of the next attempt
                    # would take one look at is_connected, publish CONNECTED and
                    # return, and poll_link cannot rescue that: the client
                    # genuinely is connected. A half-usable client is worse than
                    # none, so the next attempt has to rebuild from nothing.
                    self._client = None
                    # Every attempt for the first few, then one line in thirty:
                    # a retry that never gives up must not bury the log.
                    logger.log(
                        logging.INFO if attempt < 5 or attempt % 30 == 0 else logging.DEBUG,
                        "BLE %s: reconnect attempt %d%s failed (%s)",
                        self._name,
                        attempt + 1,
                        "" if limit is None else f"/{limit}",
                        e,
                    )
                    self._set_link(ConnectionState.RECONNECTING)
                    continue

                # The link is up. Say so before running the hook: it is true,
                # and an override that writes needs write() to work.
                logger.info(
                    "BLE %s: reconnected after %.1f s (%d attempt%s)",
                    self._name,
                    time.perf_counter() - started,
                    attempt + 1,
                    "" if attempt == 0 else "s",
                )
                self._set_link(ConnectionState.CONNECTED)
                hook_error = None
                try:
                    await self._on_reconnected()
                except asyncio.CancelledError:
                    raise
                except Exception as e:  # noqa: BLE001 - reported below
                    hook_error = e
                client = self._client
                if self._initialized and (client is None or not client.is_connected):
                    # The link died again while the hook ran -- a plug that
                    # bounced, a peripheral at the edge of range. Its disconnect
                    # callback found this loop still running and so started
                    # nothing; carry on here rather than leave the device
                    # resting at DISCONNECTED with no one retrying it.
                    logger.info(
                        "BLE %s: link dropped again right after reconnecting; retrying",
                        self._name,
                    )
                    self._set_link(ConnectionState.RECONNECTING)
                    continue
                if hook_error is not None:
                    logger.warning(
                        "BLE %s: post-reconnect hook failed (%s); the link is up "
                        "but the device may not be in its safe state",
                        self._name,
                        hook_error,
                    )
                return

            logger.error(
                "BLE %s: gave up reconnecting after %d attempts",
                self._name,
                limit,
            )
            self._set_link(ConnectionState.ERROR)
        finally:
            self._reconnect_task = None

    async def _look_for_name_first(self) -> None:
        """On a reconnect, find the peripheral by name before trying its address.

        A peripheral using BLE privacy picks a fresh random address every time
        it starts advertising -- which is every time a link drops -- so the
        address that just went away is the one most certain to be gone, and
        looking for it first cost every reconnect a full scan for nothing. The
        name does not change, and a scan for it returns the moment the
        peripheral is heard, at whatever address it has now.

        Only for a name this session has actually seen advertised: a
        peripheral whose name never reaches this host would otherwise pay an
        extra scan per attempt. Failure is not an error here; the address and
        service paths in _ensure_connected() still run.
        """
        if not (self._adv_name and self._name_seen):
            return
        try:
            await self._find_by_name()
        except Exception as e:  # noqa: BLE001 - fall through to the other paths
            logger.debug("BLE %s: name %r not heard yet (%s)", self._name, self._adv_name, e)

    async def _resubscribe(self) -> None:
        """Restore the notify subscription on a freshly built client.

        ``initialize()`` is the only other place ``start_notify`` is called, so
        without this a reconnect leaves a notify device permanently silent --
        ``_latest`` never refreshes again and ``get_state()`` returns None for
        the rest of the session. Caller holds ``self._lock``.
        """
        if not self._notify or not self._read_char or self._client is None:
            return
        self._latest = None
        await self._client.start_notify(self._read_char, self._on_notify)

    @property
    def actions(self) -> dict[str, Callable]:
        return {"write": self.write, "read": self.read}

    # --- lifecycle ---

    async def initialize(self) -> None:
        """Connect (resolving the address if needed) and subscribe if requested."""
        if not self._address and not self._adv_name:
            raise ValueError("BLE: set an 'address' or a 'name' to resolve")
        # Validated before connecting: a raise after connect would strand a
        # connected client (the peripheral stops advertising, so retry fails).
        if self._notify and not self._read_char:
            raise ValueError("BLE: 'read_char_uuid' is required when notify is enabled")
        # Taken before the lock: an initialize queued behind another (Connect
        # clicked twice) must not go on to connect after a shutdown in between.
        epoch = self._epoch
        async with self._lock:
            await self._ensure_connected()
            try:
                if self._notify:
                    self._latest = None
                    await self._client.start_notify(self._read_char, self._on_notify)
                self._raise_if_shut_down(epoch)
            except BaseException:
                await self._drop_client()
                raise
            self._initialized = True
        logger.info(
            "BLE initialized: %s (notify=%s)", self._address or self._adv_name, self._notify
        )

    async def shutdown(self) -> None:
        """Unsubscribe (best-effort) and disconnect.

        Clears ``_initialized`` FIRST so queued actions refuse to run, then does
        teardown inside try/finally so a failing stop/disconnect still clears
        state and drops the cache.
        """
        self._initialized = False
        self._epoch += 1
        # Cancel BEFORE taking the lock: the reconnect loop holds it while it
        # connects, and an emergency stop must not queue behind a retry. The
        # _initialized guard above already stops a retry from re-arming a
        # device that was just stopped; this stops it from running at all.
        task = self._reconnect_task
        self._reconnect_task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass  # expected: we just cancelled it
            except Exception:  # noqa: BLE001 - teardown must not raise
                logger.debug("BLE %s: reconnect task errored on cancel", self._name)
        try:
            async with self._lock:
                client = self._client
                self._client = None
                if client is not None:
                    if self._notify and self._read_char:
                        try:
                            await client.stop_notify(self._read_char)
                        except Exception:  # pragma: no cover - best-effort
                            logger.debug("BLE: stop_notify failed", exc_info=True)
                    try:
                        await client.disconnect()
                    except Exception as e:  # pragma: no cover - best-effort
                        logger.warning("BLE: error during disconnect: %s", e)
        finally:
            self._initialized = False
            self._latest = None
            self._set_link(ConnectionState.DISCONNECTED)

    async def _resolve_address(self) -> str:
        """Return a usable address, scanning for the advertised name if needed.

        An address that already answered this session beats the configured
        one, which a rotation may have left behind.
        """
        return self._resolved_address or self._address or await self._find_by_name()

    async def _find_by_service(self) -> str | None:
        """Address of a peripheral advertising ``service_uuid``, if exactly one is.

        The identifier of last resort, and the sturdiest available: a service
        UUID neither rotates the way a private address does nor depends on a
        scan response surviving the trip -- which is how a Zephyr device ends up
        nameless on Windows while a phone app sees it fine.

        Returns None rather than guessing when several peripherals advertise the
        service. With six identical stimulators on a bench that is the normal
        case, and picking one would connect to the wrong animal's.
        """
        if not self._service_uuid:
            return None
        from glider.hal.boards.ble_board import BLEBoard

        found = await BLEBoard.scan(timeout=RESOLVE_SCAN_S)
        matches = [p for p in found if p.advertises(self._service_uuid)]
        if not matches:
            return None
        if len(matches) > 1:
            logger.warning(
                "BLE %s: %d peripherals advertise service %s (%s); set an address "
                "or an advertised name to say which one",
                self._name,
                len(matches),
                self._service_uuid,
                ", ".join(p.label for p in matches),
            )
            return None
        logger.info(
            "BLE %s: matched service %s -> %s", self._name, self._service_uuid, matches[0].address
        )
        return matches[0].address

    async def _find_by_name(self) -> str:
        """Scan for ``name`` and return the address it is advertising *now*."""
        from bleak import BleakScanner

        dev = await BleakScanner.find_device_by_name(self._adv_name, timeout=RESOLVE_SCAN_S)
        if dev is None:
            raise RuntimeError(
                f"BLE: no peripheral advertising name {self._adv_name!r} found "
                f"within {RESOLVE_SCAN_S:.0f}s. It may be connected to something "
                f"else -- a peripheral with a central attached usually stops "
                f"advertising -- or out of range."
            )
        self._resolved_address = dev.address
        self._name_seen = True
        logger.info("BLE: resolved name %r -> %s", self._adv_name, dev.address)
        return dev.address

    async def _ensure_connected(self) -> None:
        """Open (or reopen) the BleakClient connection if not already up."""
        if self._client is not None and self._client.is_connected:
            return
        epoch = self._epoch
        try:
            from bleak import BleakClient, BleakScanner
        except ImportError as e:
            raise RuntimeError(
                "bleak not installed. Run: pip install bleak (or reinstall GLIDER)."
            ) from e
        address = await self._resolve_address()
        try:
            target = address
            if self._adv_name or self._service_uuid:
                # bleak's connect() spends its whole 30s timeout looking for an
                # address before saying it is gone, and a rotated address is the
                # ordinary case here (below). With something to fall back on,
                # look briefly first so the rescue starts in seconds. The
                # connect itself keeps bleak's full timeout, which Windows
                # spends on service discovery.
                target = await BleakScanner.find_device_by_address(address, timeout=RESOLVE_SCAN_S)
                if target is None:
                    raise RuntimeError(f"Device with address {address} was not found")
                if self._adv_name and getattr(target, "name", None) == self._adv_name:
                    self._name_seen = True
            client = BleakClient(target, disconnected_callback=self._on_disconnected)
            await client.connect()
        except Exception as exc:
            # A stored address goes stale. Many peripherals advertise a
            # *resolvable private address* that rotates every few minutes, so
            # the address the Scan button captured may name nothing by the time
            # anyone presses Connect -- bleak reports that as plainly "was not
            # found", which reads like the device is off.
            #
            # An advertised name does not rotate, so when one is configured it
            # is worth a rescan before giving up. The Scan button fills the
            # address and the operator often fills the name too, which makes
            # this the common case rather than an exotic one.
            if not self._adv_name and not self._service_uuid:
                raise
            logger.info(
                "BLE %s: no answer at %s (%s); re-resolving by name %r",
                self._name,
                address,
                exc,
                self._adv_name,
            )
            self._resolved_address = None
            # Name first when there is one -- it names *this* unit. The service
            # UUID is shared by every device of the type, so it can only help
            # when exactly one is in range.
            fresh = await self._find_by_name() if self._adv_name else None
            if fresh is None:
                fresh = await self._find_by_service()
            if fresh is None or fresh == address:
                # The name resolved to the address that just failed, so this is
                # not a rotation. Report the original failure rather than a
                # second identical one.
                raise
            client = BleakClient(fresh, disconnected_callback=self._on_disconnected)
            await client.connect()
            address = self._resolved_address = fresh

        self._client = client
        if self._epoch != epoch:
            # shutdown() ran while this connect was in flight, gave up waiting
            # for the lock it holds, and finished without it. Nobody would ever
            # close this link, and a peripheral with a central attached stops
            # advertising -- so it would be unreachable until GLIDER quits.
            await self._drop_client()
            self._raise_if_shut_down(epoch)
        logger.info("BLE: connected to %s", address)
        self._set_link(ConnectionState.CONNECTED)

    # --- value decoding ---

    def _decode_value(self, data: bytes) -> Any:
        """Decode a raw GATT payload per ``value_format``."""
        if self._value_format == "text":
            return data.decode(self._encoding, errors="replace").strip()
        if self._value_format == "int":
            return int.from_bytes(data, "little", signed=False)
        if self._value_format == "int_be":
            return int.from_bytes(data, "big", signed=False)
        if self._value_format == "hex":
            return data.hex()
        return bytes(data)  # "bytes"

    def _on_notify(self, _characteristic: Any, data: bytearray) -> None:
        """bleak notification handler: cache the latest decoded value."""
        if not self._initialized:
            # A notification scheduled (call_soon_threadsafe) just before
            # shutdown must not repopulate _latest after shutdown cleared it --
            # get_state() deliberately ignores _initialized, so a resurrected
            # sample would be logged as a fabricated post-shutdown reading.
            return
        try:
            value = self._decode_value(bytes(data))
        except Exception:
            logger.exception("BLE %s: failed to decode notification", self._name)
            return
        self._latest = (value, time.perf_counter())

    def _fresh_sample(self) -> tuple[Any, float] | None:
        sample = self._latest
        if sample is None:
            return None
        if time.perf_counter() - sample[1] > MAX_SAMPLE_AGE_S:
            return None
        return sample

    async def get_state(self) -> Any | None:
        """Latest notification value for the DataRecorder poll (None if stale/absent)."""
        sample = self._fresh_sample()
        return sample[0] if sample is not None else None

    # --- actions ---

    @staticmethod
    def _format_arg(value: Any) -> str:
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value)

    def _char_properties(self, char_uuid: str) -> set | None:
        """The connected characteristic's GATT properties, or None if unknown."""
        client = self._client
        if client is None or not char_uuid:
            return None
        try:
            char = client.services.get_characteristic(char_uuid)
            return set(char.properties) if char is not None else None
        except Exception:
            return None

    def _effective_response(self) -> bool:
        """Pick the write mode, auto-detecting from the characteristic.

        A characteristic that supports only one write mode is written that way;
        when it supports both (or its properties can't be read) the configured
        ``write_response`` preference is honored. (Ported from BLEWriteDevice.)
        """
        props = self._char_properties(self._write_char)
        if props is None:
            return self._write_response
        has_with = "write" in props
        has_without = "write-without-response" in props
        if has_with and not has_without:
            return True
        if has_without and not has_with:
            return False
        return self._write_response

    async def _ensure_ready(self) -> None:
        """``_ensure_connected``, plus the subscription a *fresh* client needs.

        ``start_notify`` binds to one BleakClient, so every client this device
        builds has to be subscribed before anyone uses it. ``initialize()`` and
        ``_reconnect_loop`` each do that for the client they build; this is the
        same guarantee for the third one -- the client ``_with_retry`` builds
        in-band, inside a caller's own write()/read().

        Without it a notify device goes permanently silent on the first blip:
        ``_ensure_connected`` publishes CONNECTED, so ``poll_link``'s backstop
        sees a live client and never fires, no reconnect task ever starts,
        ``_latest`` ages past MAX_SAMPLE_AGE_S, and ``get_state()`` returns None
        for the rest of the session while the GUI reads Ready.

        The identity check is what keeps this cheap and honest: when the
        existing client is still up ``_ensure_connected`` short-circuits and
        nothing is re-subscribed, and when it builds a new one the subscription
        moves with it. Caller holds ``self._lock`` -- ``_resubscribe``'s
        documented precondition, which both ``write()`` and ``read()`` satisfy.

        Raises if the subscribe fails, having first cleared ``self._client``:
        the guarantee this method exists to make is that nothing is ever left
        connected-but-deaf where another actor will find it and believe it.
        """
        before = self._client
        await self._ensure_connected()
        if self._client is not before:
            try:
                await self._resubscribe()
            except Exception:
                # The caller still gets the failure, but not while a connected
                # client with no start_notify on it is left in self._client for
                # someone else to find and trust. poll_link cannot reach one
                # (it is connected) and _reconnect_loop's early-out would
                # publish CONNECTED over it.
                self._client = None
                raise

    def _raise_if_shut_down(self, epoch: int) -> None:
        if self._epoch != epoch:
            raise RuntimeError(f"BLE {self._name}: shut down while connecting")

    async def _drop_client(self) -> None:
        """Clear ``self._client``, disconnecting it (best-effort) first.

        Dropping a still-connected BleakClient without disconnecting leaves the
        peripheral bonded to a handle nobody holds: it stops advertising and no
        reconnect can find it until the process exits.
        """
        client, self._client = self._client, None
        if client is not None:
            try:
                await client.disconnect()
            except Exception as e:  # noqa: BLE001 - best-effort
                logger.debug("BLE %s: disconnect while dropping client: %s", self._name, e)

    async def _with_retry(self, op: Callable) -> Any:
        """Run a GATT op, reconnecting once and retrying on a dropped link.

        Skips the retry if a shutdown ran in between (``_initialized`` is False),
        so a transient failure never re-arms a device that was just stopped.
        (Ported from BLEWriteDevice.write's retry.)

        Goes through ``_ensure_ready`` rather than ``_ensure_connected`` on both
        paths, so any link this leaves behind is subscribed as well as up, and a
        subscribe that fails leaves no client at all -- which is the invariant
        ``_reconnect_loop``'s early-out relies on.
        """
        try:
            await self._ensure_ready()
            return await op()
        except Exception:
            if not self._initialized:
                raise
            # Retry only a dropped link. With the link still up the op may well
            # have reached the peripheral (e.g. a write that timed out on its
            # ack), and resending a non-idempotent command restarts a stimulus
            # train -- so surface the error instead.
            client = self._client
            if client is not None and client.is_connected:
                raise
            await self._drop_client()
            await self._ensure_ready()
            return await op()

    async def write(self, *args: Any, retry: bool = True) -> None:
        """Write a command to ``write_char_uuid`` (comma-joins multiple args).

        Auto-detects the write mode from the characteristic and, by default,
        retries once after a reconnect if the link dropped.

        ``retry=False`` sends once over the link as it stands -- no connect, no
        retry -- and raises ConnectionError if there is no live link. That is for
        a caller that owns its own recovery: a device whose reconnect hook puts
        its state back has nothing to gain from a reconnect inside a write, which
        would only hold that caller (and anything waiting on it) up for seconds.
        """
        if not args or all(a is None for a in args):
            raise ValueError("BLE.write: command is required")
        if not self._write_char:
            raise ValueError("BLE.write: 'write_char_uuid' is not configured")
        command = ",".join(self._format_arg(a) for a in args if a is not None)
        data = command.encode(self._encoding)
        async with self._lock:
            if not self._initialized:
                raise RuntimeError(f"BLE device {self._name} is not initialized")

            def op():
                return self._client.write_gatt_char(
                    self._write_char, data, response=self._effective_response()
                )

            if retry:
                await self._with_retry(op)
            else:
                client = self._client
                if client is None or not client.is_connected:
                    raise ConnectionError(f"BLE device {self._name}: link is down")
                await op()
        logger.info("BLE: wrote %r to %s", command, self._write_char)

    async def read(self) -> Any:
        """Read the value characteristic.

        On a notify device this returns the latest pushed value (waiting briefly
        for the first one); otherwise it reads ``read_char_uuid`` on demand,
        retrying once after a reconnect if the link dropped.
        """
        if self._notify:
            return await self._await_fresh_sample()
        if not self._read_char:
            raise ValueError("BLE.read: 'read_char_uuid' is not configured")
        async with self._lock:
            if not self._initialized:
                raise RuntimeError(f"BLE device {self._name} is not initialized")
            data = await self._with_retry(lambda: self._client.read_gatt_char(self._read_char))
        return self._decode_value(bytes(data))

    async def _await_fresh_sample(self) -> Any:
        deadline = time.perf_counter() + READ_WAIT_S
        while True:
            sample = self._fresh_sample()
            if sample is not None:
                return sample[0]
            if not self._initialized:
                raise RuntimeError(f"BLE device {self._name} is not initialized")
            if time.perf_counter() >= deadline:
                raise RuntimeError(
                    f"BLE {self._name}: no notification within {READ_WAIT_S:.1f}s - "
                    "is the peripheral sending data?"
                )
            await asyncio.sleep(0.02)

    # --- serialization ---

    @classmethod
    def from_dict(cls, data: dict[str, Any], board: "BaseBoard") -> "BLEDevice":
        config = DeviceConfig(
            pins=data["config"].get("pins", {}),
            settings=data["config"].get("settings", {}),
        )
        instance = cls(board, config, data.get("name"))
        instance._id = data.get("id", instance._id)
        return instance

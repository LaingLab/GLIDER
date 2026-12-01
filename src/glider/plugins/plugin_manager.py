"""
Plugin Manager - Discovers and loads GLIDER plugins.

Plugins are Python packages that can provide:
- Hardware drivers (board implementations)
- Device types
- Node types
- UI components

Plugins are discovered from:
1. Entry points (glider.driver, glider.device, glider.node, glider.pose)
2. Plugin directory (~/.glider/plugins)
"""

import asyncio
import importlib
import importlib.util
import inspect
import json
import logging
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class PluginInfo:
    """Information about a plugin."""

    name: str
    version: str = "1.0.0"
    description: str = ""
    author: str = ""
    entry_point: str = ""  # e.g., "my_plugin:setup"
    plugin_type: str = "generic"  # "driver", "device", "node", "pose", "generic"
    requirements: list[str] = field(default_factory=list)
    enabled: bool = True
    loaded: bool = False
    module: Any | None = None
    error: str | None = None
    path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "author": self.author,
            "entry_point": self.entry_point,
            "plugin_type": self.plugin_type,
            "requirements": self.requirements,
            "enabled": self.enabled,
            "loaded": self.loaded,
            "error": self.error,
            "path": self.path,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PluginInfo":
        return cls(
            name=data["name"],
            version=data.get("version", "1.0.0"),
            description=data.get("description", ""),
            author=data.get("author", ""),
            entry_point=data.get("entry_point", ""),
            plugin_type=data.get("plugin_type", "generic"),
            requirements=data.get("requirements", []),
            enabled=data.get("enabled", True),
            path=data.get("path"),
        )


class PluginRegistrationError(Exception):
    """A plugin named a component that could not be registered."""


def _registry_for(kind: str) -> dict[str, type] | None:
    """Return the mutable registry dict a plugin component of ``kind`` belongs in.

    Returned by reference on purpose: the caller needs to *read* the current
    occupant to decide whether a write is a no-op, a conflict, or new, and the
    three registries expose no such query in common.

    That is also why ``HardwareManager.register_driver`` and
    ``FlowEngine.register_node`` are deliberately not the write path here: both
    overwrite unconditionally, which would silently let load order pick the
    winner in a collision. Do not "simplify" this back to them.
    """
    if kind == "driver":
        from glider.core.hardware_manager import HardwareManager

        return HardwareManager._driver_registry
    if kind == "device":
        from glider.hal.base_device import DEVICE_REGISTRY

        return DEVICE_REGISTRY
    if kind == "node":
        from glider.core.flow_engine import FlowEngine

        return FlowEngine._node_registry
    if kind == "pose":
        from glider.vision.pose.converters import POSE_CONVERTERS

        return POSE_CONVERTERS
    return None


# Which plugin contributed which component, as {(kind, name): plugin}.
# The registries themselves are flat name->class maps shared with the built-ins,
# so without this there is no way to ask "what did plugins add?" -- which the
# node library needs in order to offer plugin nodes without hardcoding them.
_PLUGIN_COMPONENTS: dict[tuple[str, str], str] = {}

# The subset plugins actually inserted into a registry, as {(kind, name):
# {owner, ...}} where an owner is the key the plugin is loaded under. Unload
# removes only these: GLIDER's own built-in drivers are also declared as entry
# points, and unloading those must not unregister them. A set, because one
# package's entry points (a driver and a device both called "harp", or two
# entry points into the same module tables) provide the same component; it
# leaves the registry only when the last of them is unloaded.
_PLUGIN_INSERTED: dict[tuple[str, str], set[str]] = {}


def plugin_components(kind: str) -> dict[str, str]:
    """Components of ``kind`` that plugins registered, as {name: plugin}.

    ``kind`` is one of "driver", "device", "node", "pose". Empty before any
    plugin has loaded, which is the normal state of a stock install.
    """
    return {name: plugin for (k, name), plugin in _PLUGIN_COMPONENTS.items() if k == kind}


def _register_component(
    kind: str, name: str, component: type, plugin: str, owner: str | None = None
) -> None:
    """Register one component, tolerating the same thing arriving twice.

    Duplicates are normal rather than exceptional: a package may declare both a
    ``module:Class`` entry point and a ``BOARD_DRIVERS`` table naming the same
    class, and both paths now register. Same class under the same name is a
    no-op. A *different* class under the same name is a real collision between
    two plugins, so it is logged and the first registration is kept -- silently
    overwriting would mean load order decides which hardware driver the lab gets.

    ``owner`` is the key the plugin is loaded under (``plugin`` by default);
    unloading that key releases the component.

    Raises:
        PluginRegistrationError: if ``kind`` maps to no registry. This fails the
            load rather than warning, because a class that registers nowhere is
            precisely the silent-non-registration failure this code exists to
            remove -- reporting success would hide it in a log nobody opens.
    """
    registry = _registry_for(kind)
    if registry is None:
        raise PluginRegistrationError(
            f"cannot register {name!r}: plugin type {kind!r} maps to no registry "
            f"(expected one of 'driver', 'device', 'node', 'pose')"
        )

    owner = owner or plugin
    existing = registry.get(name)
    if existing is component:
        logger.debug("Plugin %s: %s %r already registered", plugin, kind, name)
        _PLUGIN_COMPONENTS[(kind, name)] = plugin
        if (kind, name) in _PLUGIN_INSERTED:
            _PLUGIN_INSERTED[(kind, name)].add(owner)
        return
    if existing is not None:
        logger.warning(
            "Plugin %s: %s %r is already registered to %s; keeping the first",
            plugin,
            kind,
            name,
            getattr(existing, "__name__", existing),
        )
        return

    registry[name] = component
    _PLUGIN_COMPONENTS[(kind, name)] = plugin
    _PLUGIN_INSERTED[(kind, name)] = {owner}
    # The name matters and is not always the one the author expected: an entry
    # point naming a class registers under the *entry point's* name, so
    # `maimu = "...:MaimuDevice"` yields a device type called "maimu". Saying so
    # here is what turns that into a one-line diagnosis instead of a hunt.
    logger.info("Plugin %s registered %s %r", plugin, kind, name)
    logger.debug("Plugin %s: registered %s %r", plugin, kind, name)


def _refuse_shadowing(info: "PluginInfo", plugin_path: Path) -> None:
    """Refuse a directory plugin whose module name is already taken.

    A directory plugin is loaded under its own top-level name, put into
    ``sys.modules`` under it, and its parent folder goes to the front of
    ``sys.path``. A folder called ``serial`` or ``bleak`` would therefore
    replace the real package for the rest of the session. Checking only
    ``sys.modules`` misses packages that are installed but not imported yet,
    so the import system is asked too -- ``find_spec`` on a top-level name
    locates it without importing it.
    """
    top = (info.entry_point.partition(":")[0] or plugin_path.name).split(".")[0]
    root = plugin_path.resolve()

    def ours(origin: str | None) -> bool:
        if not origin:
            return False
        try:
            Path(origin).resolve().relative_to(root)
            return True
        except (OSError, ValueError):
            return False

    loaded = sys.modules.get(top)
    if loaded is not None:
        clash = not ours(getattr(loaded, "__file__", None))
    else:
        try:
            spec = importlib.util.find_spec(top)
        except (ImportError, ValueError):
            spec = None
        clash = spec is not None and not ours(spec.origin)
    if clash:
        raise ImportError(
            f"the plugin folder {plugin_path.name!r} would load as module {top!r}, "
            "which is already installed; rename the plugin folder"
        )


class PluginManager:
    """
    Manages plugin discovery, loading, and lifecycle.

    Plugins can be discovered from:
    - Python entry points (installed packages)
    - Plugin directory (local development/distribution)
    """

    # Default plugin directory
    DEFAULT_PLUGIN_DIR = Path.home() / ".glider" / "plugins"

    # Regex for validating pip requirement strings (PEP 508 subset).
    # Allows package names with optional extras, version specifiers, and environment markers.
    _REQUIREMENT_PATTERN = re.compile(
        r"^[A-Za-z0-9]([A-Za-z0-9._-]*[A-Za-z0-9])?(\[[A-Za-z0-9,._-]+\])?"
        r"(\s*(~=|==|!=|<=?|>=?|===)\s*[A-Za-z0-9.*+!_-]+)*$"
    )

    def __init__(
        self,
        plugin_dirs: list[Path] | None = None,
        enable_directory_plugins: bool = False,
    ):
        """
        Initialize the plugin manager.

        Args:
            plugin_dirs: Additional directories to search for plugins
            enable_directory_plugins: Whether to load plugins from the directory.
                Disabled by default because directory plugins execute arbitrary code.
        """
        self._plugins: dict[str, PluginInfo] = {}
        self._directory_plugins_enabled = enable_directory_plugins
        self._plugin_dirs = [self.DEFAULT_PLUGIN_DIR]
        if plugin_dirs:
            self._plugin_dirs.extend(plugin_dirs)

        # Ensure plugin directories exist. Best effort: a read-only HOME must
        # not raise here, which used to disable entry-point plugins as well.
        for plugin_dir in self._plugin_dirs:
            try:
                plugin_dir.mkdir(parents=True, exist_ok=True)
            except OSError as e:
                logger.warning(f"Could not create plugin directory {plugin_dir}: {e}")

    @property
    def plugins(self) -> dict[str, PluginInfo]:
        """Dictionary of discovered plugins."""
        return self._plugins.copy()

    @property
    def loaded_plugins(self) -> dict[str, PluginInfo]:
        """Dictionary of loaded plugins."""
        return {k: v for k, v in self._plugins.items() if v.loaded}

    def get_plugin(self, name: str) -> PluginInfo | None:
        """Get a plugin by name."""
        return self._plugins.get(name)

    async def discover_plugins(self) -> list[PluginInfo]:
        """
        Discover all available plugins.

        Searches entry points and plugin directories.

        Returns:
            List of discovered plugins
        """
        discovered = []

        # Discover from entry points
        discovered.extend(await self._discover_from_entry_points())

        # Discover from plugin directories (disabled by default — executes arbitrary code)
        if self._directory_plugins_enabled:
            logger.warning(
                "Directory plugin loading is enabled. Plugins in %s can execute "
                "arbitrary code. Only enable this if you trust the plugin source.",
                [str(d) for d in self._plugin_dirs],
            )
            for plugin_dir in self._plugin_dirs:
                discovered.extend(await self._discover_from_directory(plugin_dir))
        else:
            logger.debug("Directory plugin loading is disabled")

        # Update registry. One package may use the same entry-point name in two
        # groups (a driver and a device both called "harp"); keyed by name
        # alone the second was dropped, so qualify it by type instead.
        for plugin in discovered:
            key = plugin.name
            existing = self._plugins.get(key)
            if existing is not None and (existing.plugin_type, existing.entry_point) != (
                plugin.plugin_type,
                plugin.entry_point,
            ):
                key = f"{plugin.plugin_type}:{plugin.name}"
            self._plugins.setdefault(key, plugin)

        logger.info(f"Discovered {len(discovered)} plugins")
        return discovered

    async def _discover_from_entry_points(self) -> list[PluginInfo]:
        """Discover plugins from Python entry points."""
        discovered = []

        try:
            # Try importlib.metadata (Python 3.10+)
            try:
                from importlib.metadata import entry_points
            except ImportError:
                from importlib_metadata import entry_points

            # Look for GLIDER entry point groups
            for group in [
                "glider.driver",
                "glider.device",
                "glider.node",
                "glider.pose",
            ]:
                try:
                    # Handle different Python versions
                    eps = entry_points()
                    if hasattr(eps, "select"):
                        # Python 3.10+
                        group_eps = eps.select(group=group)
                    elif hasattr(eps, "get"):
                        # Python 3.9
                        group_eps = eps.get(group, [])
                    else:
                        # Older versions
                        group_eps = eps.get(group, [])

                    for ep in group_eps:
                        plugin_type = group.split(".")[-1]
                        info = PluginInfo(
                            name=ep.name,
                            entry_point=f"{ep.value}",
                            plugin_type=plugin_type,
                        )
                        discovered.append(info)
                        logger.debug(f"Discovered entry point plugin: {ep.name}")

                except Exception as e:
                    logger.warning(f"Error discovering entry points for {group}: {e}")

        except Exception as e:
            logger.warning(f"Entry point discovery failed: {e}")

        return discovered

    async def _discover_from_directory(self, plugin_dir: Path) -> list[PluginInfo]:
        """Discover plugins from a directory."""
        discovered = []

        if not plugin_dir.exists():
            return discovered

        try:
            dir_items = list(plugin_dir.iterdir())
        except PermissionError:
            logger.warning(f"Permission denied accessing plugin directory: {plugin_dir}")
            return discovered
        except OSError as e:
            logger.warning(f"Error accessing plugin directory {plugin_dir}: {e}")
            return discovered

        for item in dir_items:
            if item.is_dir():
                # Look for manifest.json
                manifest_path = item / "manifest.json"
                if manifest_path.exists():
                    try:
                        with open(manifest_path, encoding="utf-8") as f:
                            manifest = json.load(f)

                        info = PluginInfo.from_dict(manifest)
                        info.path = str(item)
                        discovered.append(info)
                        logger.debug(f"Discovered directory plugin: {info.name}")

                    except json.JSONDecodeError as e:
                        logger.warning(
                            f"Invalid JSON in manifest {manifest_path}: "
                            f"line {e.lineno}, column {e.colno}: {e.msg}"
                        )
                    except KeyError as e:
                        logger.warning(f"Missing required field in manifest {manifest_path}: {e}")
                    except PermissionError:
                        logger.warning(f"Permission denied reading manifest: {manifest_path}")
                    except UnicodeDecodeError as e:
                        logger.warning(f"Encoding error in manifest {manifest_path}: {e}")
                    except Exception as e:
                        logger.warning(
                            f"Unexpected error loading manifest from {item}: {type(e).__name__}: {e}"
                        )

                # Also check for __init__.py with glider_plugin info
                elif (item / "__init__.py").exists():
                    try:
                        info = PluginInfo(
                            # Module-valued on purpose. `load_plugin` already
                            # defaults the attribute to `setup`, so naming it
                            # here changes nothing for plugins that define one
                            # -- but a synthesized colon would be
                            # indistinguishable from an author writing
                            # `mod:attr`, and a missing *named* attribute is an
                            # error while a missing `setup` is not.
                            name=item.name,
                            entry_point=item.name,
                            path=str(item),
                        )
                        discovered.append(info)
                        logger.debug(f"Discovered package plugin: {info.name}")

                    except Exception as e:
                        logger.warning(f"Error discovering plugin from {item}: {e}")

        return discovered

    async def load_plugins(self) -> dict[str, bool]:
        """
        Load all enabled plugins.

        Returns:
            Dictionary of plugin_name -> success
        """
        results = {}

        for name, info in self._plugins.items():
            if info.enabled and not info.loaded:
                results[name] = await self.load_plugin(name)
            else:
                results[name] = info.loaded

        return results

    async def load_plugin(self, name: str) -> bool:
        """
        Load a specific plugin.

        Args:
            name: Plugin name

        Returns:
            True if loaded successfully
        """
        info = self._plugins.get(name)
        if info is None:
            logger.error(f"Plugin not found: {name}")
            return False

        if info.loaded:
            return True

        logger.info(f"Loading plugin: {name}")

        try:
            # Add plugin path to sys.path if needed
            if info.path:
                plugin_path = Path(info.path)
                _refuse_shadowing(info, plugin_path)
                if plugin_path.parent not in [Path(p) for p in sys.path]:
                    sys.path.insert(0, str(plugin_path.parent))

            # Parse entry point
            if info.entry_point:
                module_name, _, attr_name = info.entry_point.partition(":")
                attr_name = attr_name or "setup"

                # Import module
                if info.path:
                    # Load from file path
                    spec = importlib.util.spec_from_file_location(
                        module_name, Path(info.path) / "__init__.py"
                    )
                    if spec and spec.loader:
                        module = importlib.util.module_from_spec(spec)
                        sys.modules[module_name] = module
                        spec.loader.exec_module(module)
                    else:
                        raise ImportError(f"Could not load module from {info.path}")
                else:
                    # Load from installed package
                    module = importlib.import_module(module_name)

                info.module = module

                # What follows the colon may be a setup function *or* a
                # component class. Both shapes appear in the wild and the
                # syntax does not distinguish them, so branch on the object.
                if hasattr(module, attr_name):
                    attr = getattr(module, attr_name)
                    if inspect.isclass(attr):
                        _register_component(
                            info.plugin_type, info.name, attr, info.name, owner=name
                        )
                    elif callable(attr):
                        if asyncio.iscoroutinefunction(attr):
                            await attr()
                        else:
                            attr()
                    else:
                        raise TypeError(
                            f"entry point {info.entry_point!r} names {attr!r}, "
                            "which is neither a class nor a callable"
                        )
                elif ":" in info.entry_point:
                    # An explicit attribute that does not exist is an error. A
                    # bare module entry point is not: `setup` is optional.
                    raise AttributeError(
                        f"{module_name} has no attribute {attr_name!r} "
                        f"(from entry point {info.entry_point!r})"
                    )

                # Register plugin components
                await self._register_plugin_components(info, module, owner=name)

            info.loaded = True
            info.error = None
            logger.info(f"Successfully loaded plugin: {name}")
            return True

        except ModuleNotFoundError as e:
            info.error = f"Module not found: {e.name}"
            logger.error(f"Plugin {name} failed to load - module not found: {e.name}")
            return False

        except ImportError as e:
            info.error = f"Import error: {e}"
            logger.error(f"Plugin {name} failed to load - import error: {e}")
            return False

        except SyntaxError as e:
            info.error = f"Syntax error in {e.filename}:{e.lineno}: {e.msg}"
            logger.error(f"Plugin {name} has syntax error at {e.filename}:{e.lineno}: {e.msg}")
            return False

        except AttributeError as e:
            info.error = f"Missing attribute: {e}"
            logger.error(f"Plugin {name} failed - missing attribute: {e}")
            return False

        except TypeError as e:
            info.error = f"Type error during setup: {e}"
            logger.error(f"Plugin {name} setup function failed with type error: {e}")
            return False

        except FileNotFoundError as e:
            info.error = f"File not found: {e.filename}"
            logger.error(f"Plugin {name} failed - file not found: {e.filename}")
            return False

        except PermissionError as e:
            info.error = f"Permission denied: {e.filename}"
            logger.error(f"Plugin {name} failed - permission denied: {e.filename}")
            return False

        except PluginRegistrationError as e:
            # Well-understood, and the message is written to be shown to a user
            # on the plugin's row -- so it is not wrapped in "Unexpected error".
            info.error = str(e)
            logger.error(f"Plugin {name} failed to register a component: {e}")
            return False

        except Exception as e:
            # Catch-all for unexpected errors
            info.error = f"Unexpected error: {type(e).__name__}: {e}"
            logger.error(f"Plugin {name} failed with unexpected error: {type(e).__name__}: {e}")
            return False

    async def _register_plugin_components(
        self, info: PluginInfo, module: Any, owner: str | None = None
    ) -> None:
        """Register components a plugin exposes as module-level tables."""
        for attr_name, kind in (
            ("BOARD_DRIVERS", "driver"),
            ("DEVICE_TYPES", "device"),
            ("NODE_TYPES", "node"),
            ("POSE_CONVERTERS", "pose"),
        ):
            table = getattr(module, attr_name, None)
            if not table:
                continue
            for name, component in table.items():
                _register_component(kind, name, component, info.name, owner=owner)

    async def unload_plugin(self, name: str) -> bool:
        """
        Unload a specific plugin.

        Args:
            name: Plugin name

        Returns:
            True if unloaded successfully
        """
        info = self._plugins.get(name)
        if info is None or not info.loaded:
            return True

        logger.info(f"Unloading plugin: {name}")

        try:
            # Call teardown function if it exists
            if info.module and hasattr(info.module, "teardown"):
                teardown_func = info.module.teardown
                if asyncio.iscoroutinefunction(teardown_func):
                    await teardown_func()
                else:
                    teardown_func()

            # Take its components out of the registries, so an unloaded
            # plugin's nodes/devices are no longer offered and a reload
            # registers the new classes instead of colliding with the old.
            # Keyed by the load key, not info.name: two entry points can share
            # a name, and unloading one must leave the other's components.
            for key, owners in list(_PLUGIN_INSERTED.items()):
                if name not in owners:
                    continue
                owners.discard(name)
                if owners:
                    continue
                kind, component = key
                registry = _registry_for(kind)
                if registry is not None:
                    registry.pop(component, None)
                _PLUGIN_INSERTED.pop(key, None)
                _PLUGIN_COMPONENTS.pop(key, None)

            info.loaded = False
            info.module = None
            return True

        except Exception as e:
            logger.error(f"Error unloading plugin {name}: {e}")
            return False

    async def unload_all(self) -> None:
        """Unload all loaded plugins."""
        for name in list(self._plugins.keys()):
            await self.unload_plugin(name)

    async def reload_plugin(self, name: str) -> bool:
        """
        Reload a plugin.

        Args:
            name: Plugin name

        Returns:
            True if reloaded successfully
        """
        await self.unload_plugin(name)
        info = self._plugins.get(name)
        if info is not None and info.entry_point and not info.path:
            # import_module would hand back the cached module and its old
            # classes; re-execute it so the reload picks up the new code.
            module = sys.modules.get(info.entry_point.partition(":")[0])
            if module is not None:
                importlib.reload(module)
        return await self.load_plugin(name)

    def enable_plugin(self, name: str) -> bool:
        """Enable a plugin."""
        info = self._plugins.get(name)
        if info:
            info.enabled = True
            return True
        return False

    def disable_plugin(self, name: str) -> bool:
        """Disable a plugin."""
        info = self._plugins.get(name)
        if info:
            info.enabled = False
            return True
        return False

    async def install_requirements(self, name: str) -> bool:
        """
        Install requirements for a plugin.

        Args:
            name: Plugin name

        Returns:
            True if installation successful
        """
        info = self._plugins.get(name)
        if info is None:
            return False

        if not info.requirements:
            return True

        # Validate each requirement string to prevent command injection
        for req in info.requirements:
            if not self._REQUIREMENT_PATTERN.match(req):
                logger.error(f"Invalid requirement string for plugin {name}: {req!r}")
                return False

        logger.info(f"Installing requirements for plugin {name}: {info.requirements}")

        try:
            import subprocess

            # Off the event loop (pip can take minutes) and bounded.
            result = await asyncio.to_thread(
                subprocess.run,
                [sys.executable, "-m", "pip", "install"] + info.requirements,
                capture_output=True,
                text=True,
                timeout=600,
            )

            if result.returncode != 0:
                logger.error(f"Failed to install requirements: {result.stderr}")
                return False

            return True

        except Exception as e:
            logger.error(f"Error installing requirements: {e}")
            return False

    def get_plugin_info_list(self) -> list[dict[str, Any]]:
        """Get list of all plugins as dictionaries."""
        return [info.to_dict() for info in self._plugins.values()]

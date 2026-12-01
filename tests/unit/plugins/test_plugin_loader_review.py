"""LL-97: installer entry validation, sibling unloads, directory-plugin shadowing."""

import pytest

from glider.plugins import plugin_manager as pm
from glider.plugins.installer import install
from glider.plugins.plugin_manager import PluginInfo, PluginManager


def _manager(tmp_path, monkeypatch) -> PluginManager:
    monkeypatch.setattr(PluginManager, "DEFAULT_PLUGIN_DIR", tmp_path / "plugins")
    return PluginManager()


@pytest.mark.parametrize("requirements", [[1], [None], {"evil": "1"}, "pkg"])
async def test_malformed_requirements_are_refused_before_any_installer_runs(requirements):
    ran = []

    async def runner(args, on_output):
        ran.append(args)
        return 0, ""

    result = await install(
        {"name": "x", "pypi": "glider-x", "requirements": requirements},
        "99.0.0",
        runner=runner,
        command=lambda package, reqs: ["pip", "install", package, *reqs],
    )

    assert result.ok is False
    assert "malformed" in result.message
    assert ran == []


async def test_unloading_one_entry_point_keeps_its_siblings_components(tmp_path, monkeypatch):
    """A driver and a device both called "harp" register the same module
    tables; unloading one must not take the other's components away."""
    manager = _manager(tmp_path, monkeypatch)

    class Thing:
        pass

    registry = pm._registry_for("node")
    try:
        pm._register_component("node", "SiblingNode", Thing, "harp", owner="harp")
        pm._register_component("node", "SiblingNode", Thing, "harp", owner="device:harp")
        manager._plugins["harp"] = PluginInfo(name="harp", loaded=True)
        manager._plugins["device:harp"] = PluginInfo(name="harp", loaded=True)

        await manager.unload_plugin("harp")
        assert registry.get("SiblingNode") is Thing

        await manager.unload_plugin("device:harp")
        assert "SiblingNode" not in registry
    finally:
        registry.pop("SiblingNode", None)
        pm._PLUGIN_INSERTED.pop(("node", "SiblingNode"), None)
        pm._PLUGIN_COMPONENTS.pop(("node", "SiblingNode"), None)


async def test_a_directory_plugin_named_like_an_installed_package_is_refused(tmp_path, monkeypatch):
    """`pytest` is installed but need not be imported under that name in a
    plugin folder; loading it would replace the real package."""
    manager = _manager(tmp_path, monkeypatch)
    folder = tmp_path / "plugins" / "_pytest"
    folder.mkdir(parents=True)
    (folder / "__init__.py").write_text("raise SystemExit('must not run')\n")
    manager._plugins["_pytest"] = PluginInfo(
        name="_pytest", entry_point="_pytest", path=str(folder)
    )

    assert await manager.load_plugin("_pytest") is False
    assert "already installed" in manager._plugins["_pytest"].error


async def test_a_not_yet_imported_installed_package_is_also_refused(tmp_path, monkeypatch):
    import sys

    manager = _manager(tmp_path, monkeypatch)
    # Installed in the test environment, and not imported by anything here.
    name = "pydoc_data"
    monkeypatch.delitem(sys.modules, name, raising=False)
    folder = tmp_path / "plugins" / name
    folder.mkdir(parents=True)
    (folder / "__init__.py").write_text("")
    manager._plugins[name] = PluginInfo(name=name, entry_point=name, path=str(folder))

    assert await manager.load_plugin(name) is False
    assert "already installed" in manager._plugins[name].error


async def test_a_uniquely_named_directory_plugin_still_loads(tmp_path, monkeypatch):
    manager = _manager(tmp_path, monkeypatch)
    folder = tmp_path / "plugins" / "glider_ll97_unique_plugin"
    folder.mkdir(parents=True)
    (folder / "__init__.py").write_text("LOADED = True\n")
    manager._plugins["u"] = PluginInfo(
        name="u", entry_point="glider_ll97_unique_plugin", path=str(folder)
    )

    assert await manager.load_plugin("u") is True

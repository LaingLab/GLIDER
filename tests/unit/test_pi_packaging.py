"""Static checks on the Raspberry Pi image packaging (no Pi needed)."""

import os
import subprocess
from pathlib import Path

import pytest

from tests.unit.test_pi_update_script import BASH

PI_DIR = Path(__file__).resolve().parents[2] / "packaging" / "pi"


def _unit_values(path: Path, key: str) -> set[str]:
    """All space-separated values of ``key=`` lines in a systemd unit file."""
    values: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith(f"{key}="):
            values.update(line.split("=", 1)[1].split())
    return values


def test_glider_service_has_no_ordering_cycle_with_its_install_target():
    """LL-84: a target that Wants a unit is implicitly ordered after it.

    So the unit must not also order itself after that target (or after
    graphical.target, which sits after multi-user.target), or systemd breaks
    the cycle by dropping a start job and the kiosk never launches.
    """
    unit = PI_DIR / "stage-glider" / "files" / "glider.service"
    wanted_by = _unit_values(unit, "WantedBy")
    after = _unit_values(unit, "After")
    requires = _unit_values(unit, "Requires")

    assert wanted_by, "glider.service must be enabled by some target"
    assert not (wanted_by & after)
    assert "graphical.target" not in after
    assert "graphical.target" not in requires


def test_pi_gen_ref_matches_configured_release():
    """LL-85: pi-gen's `arm64` branch builds trixie; the config says bookworm."""
    config = (PI_DIR / "pi-gen-config").read_text(encoding="utf-8")
    assert 'RELEASE="bookworm"' in config

    root = PI_DIR.parents[1]
    for path in (PI_DIR / "build.sh", root / ".github" / "workflows" / "release-pi.yml"):
        text = path.read_text(encoding="utf-8")
        assert "--branch arm64" not in text, path
        assert "raspios-bookworm-arm64" in text, path


# --- GLIDER OS: power on into the experiment, USB sticks (LL-67/68) ------------

STAGE = PI_DIR / "stage-glider"
FILES = STAGE / "files"


def test_glider_service_always_comes_back():
    """LL-67: a crash or an Exit restarts the kiosk, and it never gives up."""
    unit = FILES / "glider.service"
    assert _unit_values(unit, "Restart") == {"always"}
    assert _unit_values(unit, "StartLimitIntervalSec") == {"0"}


def test_stage_installs_the_usb_mount_and_the_kiosk_folder():
    script = (STAGE / "00-run.sh").read_text(encoding="utf-8")
    for name in ("glider-usb-mount", "90-glider-usb.rules"):
        assert (FILES / name).is_file()
        assert f"files/{name}" in script
    assert "/etc/udev/rules.d/90-glider-usb.rules" in script
    assert "/usr/local/sbin/glider-usb-mount" in script
    assert "/home/glider/.glider/kiosk" in script


def test_udev_rule_mounts_usb_filesystems_through_the_helper_and_hides_them_from_udisks():
    rule = (FILES / "90-glider-usb.rules").read_text(encoding="utf-8")
    assert 'ENV{ID_BUS}!="usb"' in rule
    assert 'ENV{UDISKS_IGNORE}="1"' in rule  # no second, read-write desktop mount
    assert "/usr/local/sbin/glider-usb-mount add %k" in rule
    assert "/usr/local/sbin/glider-usb-mount remove %k" in rule


def test_the_app_watches_where_the_image_mounts():
    from glider.kiosk import DEFAULT_USB_ROOTS

    helper = (FILES / "glider-usb-mount").read_text(encoding="utf-8")
    assert f"${{GLIDER_USB_MOUNT_ROOT:-{DEFAULT_USB_ROOTS[0].as_posix()}}}" in helper


def _run_helper(tmp_path: Path, *args: str, fs_type: str = "vfat"):
    """Run glider-usb-mount with systemd-mount, systemd-umount and id stubbed."""
    if BASH is None:
        pytest.skip("needs bash")
    stubs = tmp_path / "bin"
    stubs.mkdir(exist_ok=True)
    log = tmp_path / "calls.log"
    for name, body in {
        "systemd-mount": f'echo "systemd-mount $*" >> "{log.as_posix()}"',
        "systemd-umount": f'echo "systemd-umount $*" >> "{log.as_posix()}"',
        "id": "echo 1001",
    }.items():
        stub = stubs / name
        stub.write_text(f"#!/bin/bash\n{body}\n", newline="\n")
        stub.chmod(0o755)
    env = dict(os.environ)
    env["GLIDER_USB_MOUNT_ROOT"] = (tmp_path / "media").as_posix()
    env["ID_FS_TYPE"] = fs_type
    script = (FILES / "glider-usb-mount").read_bytes().replace(b"\r\n", b"\n")
    copy = tmp_path / "glider-usb-mount"
    copy.write_bytes(script)
    # Prepended inside bash, in its own path form: on Windows (Git Bash) a
    # "C:/..." entry would split at the drive letter's colon.
    bin_dir = stubs.as_posix()
    if len(bin_dir) > 1 and bin_dir[1] == ":":
        bin_dir = f"/{bin_dir[0].lower()}{bin_dir[2:]}"
    command = f'PATH="{bin_dir}:$PATH" bash "{copy.as_posix()}" ' + " ".join(args)
    result = subprocess.run([BASH, "-c", command], env=env, capture_output=True, text=True)
    calls = log.read_text().splitlines() if log.exists() else []
    return result, calls


def test_mount_helper_mounts_fat_sticks_read_only_for_glider(tmp_path):
    result, calls = _run_helper(tmp_path, "add", "sda1", fs_type="vfat")
    assert result.returncode == 0, result.stderr
    (call,) = calls
    assert call.startswith("systemd-mount --no-block --collect")
    options = call.split("--options=")[1].split()[0].split(",")
    assert options[0] == "ro" and "rw" not in options
    assert {"nosuid", "nodev", "noexec", "uid=1001", "gid=1001"} <= set(options)
    assert call.endswith(f"/dev/sda1 {(tmp_path / 'media' / 'sda1').as_posix()}")


def test_mount_helper_leaves_unix_filesystems_their_own_owners(tmp_path):
    result, calls = _run_helper(tmp_path, "add", "sdb1", fs_type="ext4")
    assert result.returncode == 0, result.stderr
    options = calls[0].split("--options=")[1].split()[0].split(",")
    assert options == ["ro", "nosuid", "nodev", "noexec"]


def test_mount_helper_rejects_a_name_that_is_not_a_device(tmp_path):
    result, calls = _run_helper(tmp_path, "add", "../etc")
    assert result.returncode != 0
    assert calls == []


def test_mount_helper_unmounts_on_remove(tmp_path):
    result, calls = _run_helper(tmp_path, "remove", "sda1")
    assert result.returncode == 0, result.stderr
    assert calls == [f"systemd-umount {(tmp_path / 'media' / 'sda1').as_posix()}"]

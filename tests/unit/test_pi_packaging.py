"""Static checks on the Raspberry Pi image packaging (no Pi needed)."""

from pathlib import Path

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

"""The Pi image's ``glider-update.sh``, run against throwaway git repos.

The script is run by bash with its fixed paths pointed at a temporary checkout
and with ``sudo``, ``apt-get``, ``systemctl`` and pip stubbed out, so what is
tested is its git logic: which ref it moves to, and that it never downgrades
or leaves new code on old dependencies.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "packaging"
    / "pi"
    / "stage-glider"
    / "files"
    / "glider-update.sh"
)


def _bash() -> str | None:
    if sys.platform != "win32":
        return shutil.which("bash")
    # Git for Windows' bash, not System32's WSL launcher.
    git = shutil.which("git")
    if git is None:
        return None
    # git is Git\cmd\git.exe or Git\mingw64\bin\git.exe; bash is Git\bin.
    for root in Path(git).resolve().parents[1:3]:
        candidate = root / "bin" / "bash.exe"
        if candidate.exists():
            return str(candidate)
    return None


BASH = _bash()
pytestmark = pytest.mark.skipif(BASH is None, reason="needs bash")


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t", *args],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _commit(repo: Path, text: str) -> str:
    (repo / "a.txt").write_text(text)
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", text)
    return _git(repo, "rev-parse", "HEAD")


class _Pi:
    """An origin and an image checkout of it, plus a runner for the script."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp = tmp_path
        self.origin = tmp_path / "origin"
        self.origin.mkdir()
        _git(self.origin, "init", "-q", "-b", "main")
        self.repo = tmp_path / "repo"
        self.restarts = tmp_path / "restarts"
        self.pip_fails = tmp_path / "pip-fails"

    def clone(self, ref: str) -> None:
        _git(self.tmp, "clone", "-q", "--branch", ref, self.origin.as_posix(), "repo")

    def run(self) -> subprocess.CompletedProcess:
        text = SCRIPT.read_text(encoding="utf-8")
        stubs = (
            f'apt-get() {{ :; }}\nsystemctl() {{ echo "$*" >> "{self.restarts.as_posix()}"; }}\n'
            f'fake_pip() {{ [ ! -e "{self.pip_fails.as_posix()}" ]; }}\n'
        )
        replacements = {
            'REPO_DIR="/opt/glider/repo"': f'REPO_DIR="{self.repo.as_posix()}"',
            'LOG_FILE="/var/log/glider-update.log"': (
                f'LOG_FILE="{(self.tmp / "update.log").as_posix()}"'
            ),
            'as_glider() { sudo -u glider "$@"; }': 'as_glider() { "$@"; }',
            '"$VENV_DIR/bin/pip" install --upgrade -e "$REPO_DIR[rpi]"': "fake_pip",
            "$(date -Iseconds)": "now",
            "set -euo pipefail\n": "set -euo pipefail\n" + stubs,
        }
        for old, new in replacements.items():
            assert old in text, f"glider-update.sh no longer contains {old!r}"
            text = text.replace(old, new)
        script = self.tmp / "update.sh"
        script.write_text(text, encoding="utf-8", newline="\n")
        return subprocess.run([BASH, script.as_posix()], capture_output=True, text=True, timeout=60)

    def head(self) -> str:
        return _git(self.repo, "rev-parse", "HEAD")

    def restarted(self) -> bool:
        return self.restarts.exists()


@pytest.fixture
def pi(tmp_path) -> _Pi:
    return _Pi(tmp_path)


def test_a_branch_image_fast_forwards_its_branch_not_to_the_last_tag(pi) -> None:
    _commit(pi.origin, "one")
    _git(pi.origin, "tag", "v1.0.0")
    _git(pi.origin, "checkout", "-q", "-b", "dev")
    _commit(pi.origin, "dev one")
    pi.clone("dev")
    new = _commit(pi.origin, "dev two")

    result = pi.run()

    assert result.returncode == 0, result.stdout + result.stderr
    assert pi.head() == new  # not v1.0.0: that would be a downgrade
    assert _git(pi.repo, "symbolic-ref", "--short", "HEAD") == "dev"
    assert pi.restarted()


def test_a_tag_image_moves_to_the_newest_stable_tag(pi) -> None:
    _commit(pi.origin, "one")
    _git(pi.origin, "tag", "v1.0.0")
    pi.clone("v1.0.0")
    stable = _commit(pi.origin, "two")
    _git(pi.origin, "tag", "v1.1.0")
    for pre in ("v1.2.0rc1", "v1.2.0b1", "v1.2.0.dev1", "v1.2.0-rc2"):
        _commit(pi.origin, pre)
        _git(pi.origin, "tag", pre)

    result = pi.run()

    assert result.returncode == 0, result.stdout + result.stderr
    assert pi.head() == stable
    assert pi.restarted()


def test_a_tag_image_never_downgrades(pi) -> None:
    _commit(pi.origin, "one")
    _git(pi.origin, "tag", "v1.0.0")
    _commit(pi.origin, "two")
    _git(pi.origin, "tag", "v1.1.0")
    pi.clone("v1.1.0")
    here = pi.head()

    result = pi.run()

    assert result.returncode == 0, result.stdout + result.stderr
    assert pi.head() == here
    assert not pi.restarted()


def test_no_release_tag_leaves_the_image_alone(pi) -> None:
    _commit(pi.origin, "one")
    _git(pi.origin, "tag", "plugin-v1")  # not a GLIDER release
    pi.clone("plugin-v1")
    here = pi.head()

    result = pi.run()

    assert result.returncode == 0, result.stdout + result.stderr
    assert pi.head() == here
    assert not pi.restarted()


def test_failed_dependency_install_puts_a_tag_image_back(pi) -> None:
    _commit(pi.origin, "one")
    _git(pi.origin, "tag", "v1.0.0")
    pi.clone("v1.0.0")
    here = pi.head()
    _commit(pi.origin, "two")
    _git(pi.origin, "tag", "v1.1.0")
    pi.pip_fails.touch()

    result = pi.run()

    assert result.returncode == 1
    assert pi.head() == here  # code matches the dependencies still installed
    assert not pi.restarted()


def test_failed_dependency_install_puts_a_branch_image_back(pi) -> None:
    here = _commit(pi.origin, "one")
    pi.clone("main")
    _commit(pi.origin, "two")
    pi.pip_fails.touch()

    result = pi.run()

    assert result.returncode == 1
    assert pi.head() == here
    assert _git(pi.repo, "symbolic-ref", "--short", "HEAD") == "main"
    assert not pi.restarted()

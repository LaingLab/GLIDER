"""In-app update checker.

On application startup we run a single, cheap, best-effort check against
GitHub. A git checkout (what the installers make) is compared with the branch
it follows -- ``dev`` if it tracks dev (the preview channel), else ``main``: if
that branch has commits the checkout lacks, the dialog offers to ``git pull``
them. A prebuilt app has no checkout, and a checkout detached at a release tag
follows no branch, so both fall back to GitHub Releases and offer to open the
newer release's page. Either way the dialog has three actions:

* **Update now** / **Download** — pull the branch, or open the release page.
* **Later** — dismiss; check again next launch.
* **Don't ask again** — suppress future prompts *for this specific version*
  (a release tag, or the commit the branch is at). The next one resets it.

The check is strictly non-blocking: it runs on a :class:`QThread`, has a 5-second
timeout, and silently swallows all network errors. The user must never see a
traceback or a "could not connect" toast at launch because of us — we'd rather
miss a prompt than scare non-technical lab staff.

Design invariants
-----------------
* Pure logic (:func:`is_newer`, :func:`fetch_latest_release`) is importable and
  unit-testable without a :class:`QApplication`. The Qt plumbing lives in
  :class:`UpdateChecker` and is exercised via ``pytest-qt``.
* Persistent "skip this version" state is stored in :class:`QSettings` under the
  organisation set in ``__main__.py`` (``LaingLab / GLIDER``) — matching where
  every other user preference lives. Key: ``updater/skipped_version``.
* The GitHub owner/repo is defined in one place (:data:`OWNER` / :data:`REPO`)
  so a future fork or move is a one-line edit.
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import NamedTuple

import httpx
from PySide6.QtCore import QObject, QSettings, QThread, QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QMessageBox, QWidget

from glider._version import __version__
from glider.core.error_text import describe_failure
from packaging import version

logger = logging.getLogger(__name__)

# GitHub coordinates. Change these in a single place if the project ever
# moves; the Pi Imager manifest and release workflow should be kept in sync.
OWNER = "LaingLab"
REPO = "glider"
RELEASES_API = f"https://api.github.com/repos/{OWNER}/{REPO}/releases/latest"
RELEASES_PAGE = f"https://github.com/{OWNER}/{REPO}/releases/latest"
# The update channel is the branch the checkout follows: ``dev`` for a checkout
# that tracks dev (the preview, ``install.sh --channel dev``), ``main`` for
# anything else. There is no setting to drift out of step with the checkout.
BRANCH = "main"
DEV_BRANCH = "dev"
COMPARE_API = f"https://api.github.com/repos/{OWNER}/{REPO}/compare/{{base}}...{{branch}}"

# src/glider/updater.py -> the checkout. Only a checkout if it holds ``.git``
# (a directory, or a file in a worktree); a prebuilt app has neither.
REPO_DIR = Path(__file__).resolve().parents[2]

# How long we're willing to block a worker thread on the GitHub API before
# giving up. Five seconds is long enough for a slow home/lab connection and
# short enough that a dead network doesn't leave threads lingering.
REQUEST_TIMEOUT_SECONDS = 5.0

# QSettings key for the "don't show this version again" flag. Scoped under
# ``updater/`` so it doesn't collide with other preferences.
SKIPPED_VERSION_KEY = "updater/skipped_version"


class UpdateInfo(NamedTuple):
    """Immutable description of a release fetched from GitHub."""

    latest_version: str
    release_url: str
    release_notes: str
    # Commits the branch is ahead of the checkout; None for a release check.
    commits_behind: int | None = None
    # The branch compared with (``main`` or ``dev``); None for a release check.
    branch: str | None = None


# --- Pure helpers (testable without Qt) --------------------------------------


def parse_version(v: str) -> version.Version:
    """Parse a version string, tolerant of a leading ``v`` or ``V``.

    GitHub release tags conventionally look like ``v1.2.3``; our in-code
    version is ``1.2.3``. Normalising both sides lets comparisons Just Work.
    """
    return version.parse(v.lstrip("vV").strip())


def is_newer(latest: str, current: str) -> bool:
    """Return True iff ``latest`` represents a strictly newer release.

    Returns False on any parsing failure — we never want a malformed tag on
    GitHub to cause us to nag the user about a "newer version" that isn't.
    """
    try:
        return parse_version(latest) > parse_version(current)
    except version.InvalidVersion:
        logger.debug("Could not parse version strings: latest=%r current=%r", latest, current)
        return False


def fetch_latest_release(
    timeout: float = REQUEST_TIMEOUT_SECONDS,
    *,
    api_url: str = RELEASES_API,
) -> UpdateInfo | None:
    """Query GitHub's latest-release endpoint.

    Returns None on any failure (network, HTTP error, missing fields, draft
    release, or prerelease tag). The ``api_url`` argument exists for tests —
    nothing in the app overrides it.
    """
    try:
        response = httpx.get(
            api_url,
            timeout=timeout,
            headers={"Accept": "application/vnd.github+json"},
        )
        response.raise_for_status()
        data = response.json()
    except Exception:
        # We want truly any failure mode — DNS, TLS, 404, 403 rate-limit,
        # JSON parse errors — to degrade silently. Log at debug so noise
        # doesn't end up in user-visible logs.
        logger.debug("Update check failed", exc_info=True)
        return None

    # Ignore drafts and prereleases — a stable lab tool shouldn't ever get
    # nagged about a 1.3.0-rc1 during a real experiment.
    if data.get("draft") or data.get("prerelease"):
        return None

    tag_name = data.get("tag_name")
    if not tag_name:
        return None
    # The prerelease flag is set by hand on GitHub; a PEP 440 pre-release
    # spelling (v1.1.0rc1, v1.1.0b1, v1.1.0.dev1) is one whatever the flag says.
    try:
        if parse_version(tag_name).is_prerelease:
            return None
    except version.InvalidVersion:
        pass  # is_newer() already refuses to offer an unparseable tag

    return UpdateInfo(
        latest_version=tag_name,
        release_url=data.get("html_url") or RELEASES_PAGE,
        release_notes=(data.get("body") or "").strip(),
    )


def _git_out(repo_dir: Path, *args: str) -> str | None:
    """stdout of a git command in the checkout, or None if it fails."""
    if not (repo_dir / ".git").exists():
        return None
    try:
        out = subprocess.run(
            ["git", "-C", str(repo_dir), *args],
            capture_output=True,
            text=True,
            timeout=REQUEST_TIMEOUT_SECONDS,
            check=True,
        )
    except Exception:
        logger.debug("git %s failed", " ".join(args), exc_info=True)
        return None
    return out.stdout.strip() or None


def local_commit(repo_dir: Path = REPO_DIR) -> str | None:
    """The checkout's HEAD commit, or None when this isn't a git checkout."""
    return _git_out(repo_dir, "rev-parse", "HEAD")


def update_branch(repo_dir: Path = REPO_DIR) -> str | None:
    """The branch this checkout updates from, or None if HEAD is detached.

    ``dev`` when the checked-out branch is ``dev`` or tracks ``origin/dev``;
    ``main`` for every other branch. A detached HEAD (a Pi image baked from a
    release tag, or a tag checked out by hand) follows no branch: pulling one
    into it would move it off its release, and leave it on no branch for the
    installer's ``git pull`` to update, so it is treated as a release install.
    """
    branch = _git_out(repo_dir, "symbolic-ref", "--short", "-q", "HEAD")
    if branch is None:
        return None
    upstream = _git_out(repo_dir, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}")
    if upstream and upstream.startswith("origin/"):
        branch = upstream.removeprefix("origin/")
    return DEV_BRANCH if branch == DEV_BRANCH else BRANCH


def fetch_branch_update(
    base: str,
    timeout: float = REQUEST_TIMEOUT_SECONDS,
    *,
    branch: str = BRANCH,
    api_url: str = COMPARE_API,
) -> UpdateInfo | None:
    """How far GitHub's ``branch`` is ahead of commit ``base``.

    Returns None on any failure, including a ``base`` GitHub has never seen
    (an unpushed local commit), which GitHub answers with a 404.
    """
    try:
        response = httpx.get(
            api_url.format(base=base, branch=branch),
            timeout=timeout,
            headers={"Accept": "application/vnd.github+json"},
        )
        response.raise_for_status()
        data = response.json()
        behind = int(data["ahead_by"])  # branch is ahead of base by this many
        commits = data.get("commits") or []
        head = commits[-1]["sha"] if commits else base
    except Exception:
        logger.debug("Update check failed", exc_info=True)
        return None

    # Newest first, subject lines only — the dialog shows a handful.
    subjects = [(c.get("commit", {}).get("message") or "").splitlines()[0:1] for c in commits]
    notes = "\n".join(f"• {s[0]}" for s in reversed(subjects) if s)
    return UpdateInfo(
        latest_version=head,
        release_url=data.get("html_url") or f"https://github.com/{OWNER}/{REPO}",
        release_notes=notes,
        commits_behind=behind,
        branch=branch,
    )


def fetch_update() -> UpdateInfo | None:
    """Compare a checkout with the branch it follows; anything else with the
    latest release (a prebuilt app, or a checkout detached at a release tag)."""
    base = local_commit()
    branch = update_branch() if base else None
    if branch is None:
        return fetch_latest_release()
    return fetch_branch_update(base, branch=branch)


def pull_branch(repo_dir: Path = REPO_DIR, branch: str = BRANCH) -> tuple[bool, str]:
    """``git pull --ff-only`` the checkout. Returns (ok, message for the user).

    Fast-forward only, so local changes or a diverged branch make it refuse
    rather than merge — the user's checkout is never left mid-merge.
    """
    try:
        before = local_commit(repo_dir)
        out = subprocess.run(
            ["git", "-C", str(repo_dir), "pull", "--ff-only", "origin", branch],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except Exception as exc:
        return False, str(exc)
    if out.returncode != 0:
        return False, (out.stderr or out.stdout).strip()
    changed = subprocess.run(
        ["git", "-C", str(repo_dir), "diff", "--name-only", f"{before}..HEAD"],
        capture_output=True,
        text=True,
    ).stdout.split()
    # ponytail: dependencies are only flagged, not installed — reinstalling
    # needs the extras the installer was run with, which we don't record.
    if "pyproject.toml" in changed or "uv.lock" in changed:
        return True, (
            "GLIDER was updated, and its dependencies changed.\n"
            "Run the installer again (with the same options) before restarting."
        )
    return True, "GLIDER was updated. Restart it to use the new version."


def update_available(info: UpdateInfo, current_version: str) -> bool:
    """Whether ``info`` describes something newer than what is running."""
    if info.commits_behind is not None:
        return info.commits_behind > 0
    return is_newer(info.latest_version, current_version)


# --- Qt plumbing -------------------------------------------------------------


class _UpdateFetcher(QThread):
    """Worker thread that hits the GitHub API exactly once.

    We use a dedicated :class:`QThread` rather than :class:`QThreadPool` because
    the work is a single, short, one-shot I/O call and the lifetime management
    is trivial. The parent :class:`UpdateChecker` owns this thread.
    """

    result = Signal(object)  # emits UpdateInfo | None

    def run(self) -> None:  # pragma: no cover — thin wrapper; logic in fetch_latest_release
        self.result.emit(fetch_update())


class UpdateChecker(QObject):
    """Controller that runs a release check and prompts the user about results.

    The same instance handles both modes:

    * ``check(silent=True)`` — run at startup, only shows UI if an update is
      available and the user hasn't already said "don't ask again" for it.
    * ``check(silent=False)`` — run from Help → Check for Updates, always shows
      some kind of UI (up-to-date, error, or update-available).

    The two modes share the worker thread and result-handling path.
    """

    # Emitted after every check, regardless of outcome. Mostly useful for
    # tests, but also consumed by e.g. a status-bar "last checked" indicator
    # if anyone wants to wire one up later.
    check_complete = Signal(object)  # UpdateInfo | None

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        current_version: str | None = None,
        settings: QSettings | None = None,
    ) -> None:
        super().__init__(parent)
        self._parent_widget = parent
        self._current_version = current_version or __version__
        # Injecting QSettings keeps tests free of the global organisation/app
        # name state set up by QApplication.
        self._settings = settings if settings is not None else QSettings()
        self._thread: _UpdateFetcher | None = None
        self._silent = True

    # --- Public API ---

    def check(self, *, silent: bool) -> None:
        """Start a check, or join the one already in flight.

        Joining a check in flight with ``silent=False`` makes its result
        speak: someone who picks Help → Check for Updates while the startup
        check is still out must still be told the answer.
        """
        if self._thread is not None:
            if not silent:
                self._silent = False
            logger.debug("Update check already in flight; joining it")
            return
        self._silent = silent
        thread = _UpdateFetcher(self)
        thread.result.connect(self._on_result)
        # Forget the thread before Qt deletes it. Holding on to it was why the
        # second check did nothing: the startup check's thread was
        # deleteLater'd, and asking the dead wrapper isRunning() raised inside
        # the menu action's slot, so the click vanished with no dialog.
        thread.finished.connect(self._on_thread_finished)
        thread.finished.connect(thread.deleteLater)
        self._thread = thread
        thread.start()

    @Slot()
    def _on_thread_finished(self) -> None:
        self._thread = None

    # --- Internals ---

    @Slot(object)
    def _on_result(self, info: UpdateInfo | None) -> None:
        """Handle the worker's result on the GUI thread."""
        self.check_complete.emit(info)

        if info is None:
            if not self._silent:
                QMessageBox.information(
                    self._parent_widget,
                    "Check for Updates",
                    "Could not reach the update server.\nPlease try again later.",
                )
            return

        if not update_available(info, self._current_version):
            if not self._silent:
                latest = (
                    f"has everything on {info.branch or BRANCH}"
                    if info.commits_behind is not None
                    else "is the latest release"
                )
                QMessageBox.information(
                    self._parent_widget,
                    "Check for Updates",
                    "You already have the latest update.\n\n"
                    f"GLIDER {self._current_version} {latest}.",
                )
            return

        # Newer version exists. In silent (startup) mode, honour the
        # "don't ask again for this specific tag" preference. The manual
        # Help → Check for Updates path always shows the prompt so the user
        # can un-snooze by choosing "Later" or "Download".
        skipped = self._settings.value(SKIPPED_VERSION_KEY, "", type=str)
        if self._silent and skipped == info.latest_version:
            logger.debug("Suppressing update prompt for skipped version %s", skipped)
            return

        self._show_prompt(info)

    def _show_prompt(self, info: UpdateInfo) -> None:
        """Show the three-button update dialog and act on the user's choice."""
        box = QMessageBox(self._parent_widget)
        box.setWindowTitle("GLIDER Update Available")
        box.setIcon(QMessageBox.Icon.Information)
        from_branch = info.commits_behind is not None
        branch = info.branch or BRANCH
        if from_branch:
            n = info.commits_behind
            box.setText(f"{n} new change{'s' if n != 1 else ''} on {branch} since your copy.")
        else:
            box.setText(
                f"GLIDER {info.latest_version} is available.\n"
                f"You have version {self._current_version}."
            )
        if info.release_notes:
            # Trim to a handful of lines — full release notes can be very
            # long and we don't want the dialog to grow without bound.
            snippet_lines = info.release_notes.splitlines()[:8]
            box.setInformativeText("\n".join(snippet_lines))

        download_btn = box.addButton(
            "Update now" if from_branch else "Download", QMessageBox.ButtonRole.AcceptRole
        )
        later_btn = box.addButton("Later", QMessageBox.ButtonRole.RejectRole)
        skip_btn = box.addButton("Don't ask again", QMessageBox.ButtonRole.DestructiveRole)
        box.setDefaultButton(download_btn)

        box.exec()
        clicked = box.clickedButton()

        if clicked is download_btn and from_branch:
            ok, message = pull_branch(branch=branch)
            if ok:
                QMessageBox.information(self._parent_widget, "GLIDER Updated", message)
            else:
                QMessageBox.warning(
                    self._parent_widget,
                    "Update Failed",
                    describe_failure(
                        f"Could not update to the latest {branch}",
                        message,
                        next_step="Check the internet connection and that the GLIDER "
                        "folder has no local changes, then check for updates again.",
                    ),
                )
        elif clicked is download_btn:
            QDesktopServices.openUrl(QUrl(info.release_url))
        elif clicked is skip_btn:
            self._settings.setValue(SKIPPED_VERSION_KEY, info.latest_version)
            logger.info("User opted to skip version %s", info.latest_version)
        # "Later" is the default fallback — no state change.
        del later_btn  # silence unused-local in strict mode


def schedule_startup_check(main_window: QWidget, *, delay_ms: int = 3000) -> UpdateChecker:
    """Kick off a silent update check a few seconds after the window shows.

    Returning the :class:`UpdateChecker` keeps it alive (otherwise the QObject
    would be garbage-collected mid-flight). Callers should store the returned
    reference on the main window.
    """
    from PySide6.QtCore import QTimer

    checker = UpdateChecker(main_window)
    # Delay so the first-paint isn't competing with a cold-start network
    # syscall; this also makes it obvious that the window came up first.
    QTimer.singleShot(delay_ms, lambda: checker.check(silent=True))
    return checker

"""Unit tests for ``glider.updater``.

Split into three groups matching the module's own structure:

* Pure version-comparison logic (no Qt, no network).
* HTTP layer (monkeypatched :func:`httpx.get` — no real network calls).
* Qt controller (requires ``qapp`` from ``pytest-qt``).
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import httpx
import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QMessageBox

from glider.updater import (
    SKIPPED_VERSION_KEY,
    UpdateChecker,
    UpdateInfo,
    fetch_branch_update,
    fetch_latest_release,
    fetch_update,
    is_newer,
    local_commit,
    parse_version,
    pull_branch,
    update_branch,
)

# --- Pure logic --------------------------------------------------------------


class TestVersionParsing:
    def test_strips_v_prefix(self) -> None:
        assert str(parse_version("v1.2.3")) == "1.2.3"

    def test_strips_capital_v(self) -> None:
        assert str(parse_version("V2.0.0")) == "2.0.0"

    def test_accepts_bare(self) -> None:
        assert str(parse_version("1.2.3")) == "1.2.3"

    def test_handles_whitespace(self) -> None:
        assert str(parse_version("  v1.2.3 ")) == "1.2.3"


class TestIsNewer:
    def test_newer_patch(self) -> None:
        assert is_newer("1.0.1", "1.0.0") is True

    def test_newer_minor(self) -> None:
        assert is_newer("1.1.0", "1.0.9") is True

    def test_newer_major(self) -> None:
        assert is_newer("2.0.0", "1.99.0") is True

    def test_equal(self) -> None:
        assert is_newer("1.0.0", "1.0.0") is False

    def test_older(self) -> None:
        assert is_newer("1.0.0", "1.0.1") is False

    def test_tag_prefix_both_sides(self) -> None:
        assert is_newer("v1.2.0", "v1.1.0") is True

    def test_mixed_prefix(self) -> None:
        # GitHub tag is v-prefixed; our in-code version is bare.
        assert is_newer("v1.2.0", "1.1.9") is True

    def test_invalid_latest_returns_false(self) -> None:
        # A garbage tag on GitHub must never cause us to nag the user.
        assert is_newer("not-a-version", "1.0.0") is False

    def test_invalid_current_returns_false(self) -> None:
        assert is_newer("1.0.0", "not-a-version") is False


# --- HTTP layer --------------------------------------------------------------


def _make_response(status_code: int = 200, json_body: dict | None = None) -> MagicMock:
    """Build a minimal stand-in for :class:`httpx.Response`."""
    r = MagicMock(spec=httpx.Response)
    r.status_code = status_code
    r.json.return_value = json_body or {}
    if status_code >= 400:
        r.raise_for_status.side_effect = httpx.HTTPStatusError(
            f"{status_code}", request=MagicMock(), response=r
        )
    else:
        r.raise_for_status.return_value = None
    return r


class TestFetchLatestRelease:
    def test_happy_path(self) -> None:
        payload = {
            "tag_name": "v1.3.0",
            "html_url": "https://github.com/LaingLab/glider/releases/tag/v1.3.0",
            "body": "## What's new\n- Thing A\n- Thing B",
            "draft": False,
            "prerelease": False,
        }
        with patch("glider.updater.httpx.get", return_value=_make_response(200, payload)):
            info = fetch_latest_release()
        assert info is not None
        assert info.latest_version == "v1.3.0"
        assert "releases/tag/v1.3.0" in info.release_url
        assert "Thing A" in info.release_notes

    def test_network_error_returns_none(self) -> None:
        with patch("glider.updater.httpx.get", side_effect=httpx.ConnectError("dns")):
            assert fetch_latest_release() is None

    def test_timeout_returns_none(self) -> None:
        with patch("glider.updater.httpx.get", side_effect=httpx.ReadTimeout("slow")):
            assert fetch_latest_release() is None

    def test_http_error_returns_none(self) -> None:
        with patch("glider.updater.httpx.get", return_value=_make_response(403)):
            # 403 typically means rate-limited; we must degrade silently.
            assert fetch_latest_release() is None

    def test_draft_is_ignored(self) -> None:
        payload = {"tag_name": "v1.3.0", "draft": True, "prerelease": False}
        with patch("glider.updater.httpx.get", return_value=_make_response(200, payload)):
            assert fetch_latest_release() is None

    def test_prerelease_is_ignored(self) -> None:
        payload = {"tag_name": "v1.3.0-rc1", "draft": False, "prerelease": True}
        with patch("glider.updater.httpx.get", return_value=_make_response(200, payload)):
            assert fetch_latest_release() is None

    @pytest.mark.parametrize("tag", ["v1.1.0rc1", "v1.1.0b1", "v1.1.0a2", "v1.1.0.dev1"])
    def test_pep440_prerelease_spelling_is_ignored_without_the_flag(self, tag) -> None:
        # The flag is set by hand on GitHub; a forgotten tick must not offer
        # a release candidate to a lab machine as the stable update.
        payload = {"tag_name": tag, "draft": False, "prerelease": False}
        with patch("glider.updater.httpx.get", return_value=_make_response(200, payload)):
            assert fetch_latest_release() is None

    def test_missing_tag_returns_none(self) -> None:
        # Shouldn't happen in practice, but the API contract isn't ours.
        with patch("glider.updater.httpx.get", return_value=_make_response(200, {})):
            assert fetch_latest_release() is None


class TestFetchMainUpdate:
    def test_counts_commits_main_is_ahead(self) -> None:
        payload = {
            "ahead_by": 2,
            "html_url": "https://github.com/LaingLab/glider/compare/abc...main",
            "commits": [
                {"sha": "c1", "commit": {"message": "feat: one\n\nbody"}},
                {"sha": "c2", "commit": {"message": "fix: two"}},
            ],
        }
        with patch("glider.updater.httpx.get", return_value=_make_response(200, payload)) as get:
            info = fetch_branch_update("abc")
        assert "compare/abc...main" in get.call_args.args[0]
        assert info is not None
        assert info.commits_behind == 2
        assert info.latest_version == "c2"  # the commit main is at
        assert info.release_notes == "• fix: two\n• feat: one"  # newest first, subjects

    def test_up_to_date(self) -> None:
        payload = {"ahead_by": 0, "commits": []}
        with patch("glider.updater.httpx.get", return_value=_make_response(200, payload)):
            info = fetch_branch_update("abc")
        assert info is not None and info.commits_behind == 0

    def test_compares_with_the_given_branch(self) -> None:
        payload = {"ahead_by": 1, "commits": [{"sha": "d1", "commit": {"message": "x"}}]}
        with patch("glider.updater.httpx.get", return_value=_make_response(200, payload)) as get:
            info = fetch_branch_update("abc", branch="dev")
        assert get.call_args.args[0].endswith("compare/abc...dev")
        assert info is not None and info.branch == "dev"

    def test_unknown_commit_returns_none(self) -> None:
        # An unpushed local commit: GitHub 404s the compare.
        with patch("glider.updater.httpx.get", return_value=_make_response(404)):
            assert fetch_branch_update("abc") is None


class TestCheckoutDetection:
    def test_not_a_checkout(self, tmp_path) -> None:
        assert local_commit(tmp_path) is None

    def test_this_checkout_has_a_commit(self) -> None:
        # The suite runs from a checkout, so the real one resolves.
        assert local_commit() is not None

    def test_prebuilt_app_falls_back_to_releases(self) -> None:
        with (
            patch("glider.updater.local_commit", return_value=None),
            patch("glider.updater.fetch_latest_release", return_value="release") as rel,
        ):
            assert fetch_update() == "release"
        rel.assert_called_once()

    def test_checkout_compares_with_main(self) -> None:
        # update_branch is patched too: left real, it reads this checkout's
        # branch, so the test would depend on what the suite runs from.
        with (
            patch("glider.updater.local_commit", return_value="abc"),
            patch("glider.updater.update_branch", return_value="main"),
            patch("glider.updater.fetch_branch_update", return_value="main") as main,
        ):
            assert fetch_update() == "main"
        main.assert_called_once_with("abc", branch="main")

    def test_dev_checkout_compares_with_dev(self) -> None:
        with (
            patch("glider.updater.local_commit", return_value="abc"),
            patch("glider.updater.update_branch", return_value="dev"),
            patch("glider.updater.fetch_branch_update", return_value="dev") as fetch,
        ):
            assert fetch_update() == "dev"
        fetch.assert_called_once_with("abc", branch="dev")

    def test_detached_checkout_falls_back_to_releases(self) -> None:
        # A Pi image baked from a release tag: comparing it with main and
        # pulling main into it would move it off its release.
        with (
            patch("glider.updater.local_commit", return_value="abc"),
            patch("glider.updater.update_branch", return_value=None),
            patch("glider.updater.fetch_branch_update") as fetch,
            patch("glider.updater.fetch_latest_release", return_value="release"),
        ):
            assert fetch_update() == "release"
        fetch.assert_not_called()


def _git(repo, *args) -> str:
    import subprocess

    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


class TestPullBranch:
    """Real git against a local "origin" — no network."""

    @pytest.fixture
    def clone(self, tmp_path):
        origin = tmp_path / "origin"
        origin.mkdir()
        _git(origin, "init", "-q", "-b", "main")
        _git(origin, "config", "user.email", "t@t")
        _git(origin, "config", "user.name", "t")
        (origin / "a.txt").write_text("1")
        _git(origin, "add", ".")
        _git(origin, "commit", "-qm", "one")
        _git(tmp_path, "clone", "-q", str(origin), "clone")
        return origin, tmp_path / "clone"

    def _commit(self, origin, name, text) -> None:
        (origin / name).write_text(text)
        _git(origin, "add", ".")
        _git(origin, "commit", "-qm", name)

    def test_fast_forwards(self, clone) -> None:
        origin, local = clone
        self._commit(origin, "a.txt", "2")
        ok, message = pull_branch(local)
        assert ok and "Restart" in message
        assert (local / "a.txt").read_text() == "2"

    def test_flags_dependency_changes(self, clone) -> None:
        origin, local = clone
        self._commit(origin, "pyproject.toml", "[project]")
        ok, message = pull_branch(local)
        assert ok and "installer" in message

    def test_refuses_to_merge_a_diverged_checkout(self, clone) -> None:
        origin, local = clone
        self._commit(origin, "a.txt", "2")
        _git(local, "config", "user.email", "t@t")
        _git(local, "config", "user.name", "t")
        self._commit(local, "b.txt", "local work")
        ok, _ = pull_branch(local)
        assert not ok
        assert (local / "a.txt").read_text() == "1"  # untouched

    def test_pulls_dev_into_a_dev_checkout(self, clone) -> None:
        origin, local = clone
        _git(origin, "checkout", "-q", "-b", "dev")
        self._commit(origin, "a.txt", "dev")
        _git(local, "fetch", "-q", "origin")
        _git(local, "checkout", "-q", "-b", "dev", "--track", "origin/dev")
        self._commit(origin, "a.txt", "dev 2")
        _git(origin, "checkout", "-q", "main")
        self._commit(origin, "c.txt", "main only")

        ok, _ = pull_branch(local, branch="dev")
        assert ok
        assert (local / "a.txt").read_text() == "dev 2"
        assert not (local / "c.txt").exists()  # main's commits stay on main


class TestUpdateBranch:
    """Which branch a checkout updates from — real git, no network."""

    @pytest.fixture
    def clone(self, tmp_path):
        origin = tmp_path / "origin"
        origin.mkdir()
        _git(origin, "init", "-q", "-b", "main")
        _git(origin, "config", "user.email", "t@t")
        _git(origin, "config", "user.name", "t")
        (origin / "a.txt").write_text("1")
        _git(origin, "add", ".")
        _git(origin, "commit", "-qm", "one")
        _git(origin, "tag", "v1.0.0")
        _git(origin, "branch", "dev")
        _git(tmp_path, "clone", "-q", str(origin), "clone")
        return tmp_path / "clone"

    def test_main_follows_main(self, clone) -> None:
        assert update_branch(clone) == "main"

    def test_dev_follows_dev(self, clone) -> None:
        _git(clone, "checkout", "-q", "dev")
        assert update_branch(clone) == "dev"

    def test_a_branch_tracking_dev_follows_dev(self, clone) -> None:
        _git(clone, "checkout", "-q", "-b", "preview", "--track", "origin/dev")
        assert update_branch(clone) == "dev"

    def test_a_feature_branch_follows_main(self, clone) -> None:
        _git(clone, "checkout", "-q", "-b", "my-feature")
        assert update_branch(clone) == "main"

    def test_detached_at_a_tag_follows_no_branch(self, clone) -> None:
        _git(clone, "checkout", "-q", "v1.0.0")
        assert update_branch(clone) is None

    def test_not_a_checkout(self, tmp_path) -> None:
        assert update_branch(tmp_path) is None


# --- Qt controller -----------------------------------------------------------


@pytest.fixture
def isolated_settings(tmp_path, monkeypatch) -> QSettings:
    """A QSettings backed by a fresh INI file — no cross-test leakage."""
    ini = tmp_path / "glider-test.ini"
    s = QSettings(str(ini), QSettings.Format.IniFormat)
    # Clear anything a previous import may have populated.
    s.clear()
    return s


class TestUpdateCheckerResultHandling:
    """Exercise :meth:`UpdateChecker._on_result` directly.

    Bypassing the worker thread keeps these tests fast and deterministic; the
    thread is a thin wrapper around :func:`fetch_latest_release`, which is
    already covered above.
    """

    def test_silent_mode_no_ui_when_up_to_date(self, qapp, isolated_settings, monkeypatch) -> None:
        checker = UpdateChecker(parent=None, current_version="1.0.0", settings=isolated_settings)
        shown = []
        monkeypatch.setattr(
            "glider.updater.QMessageBox.information",
            lambda *a, **k: shown.append(("info", a, k)),
        )
        # No prompt branch either — just track _show_prompt calls.
        monkeypatch.setattr(
            UpdateChecker, "_show_prompt", lambda self, info: shown.append(("prompt", info))
        )

        checker._silent = True
        checker._on_result(UpdateInfo("1.0.0", "https://x", ""))

        assert shown == []  # nothing user-visible when silent and up-to-date

    def test_manual_mode_shows_up_to_date(self, qapp, isolated_settings, monkeypatch) -> None:
        checker = UpdateChecker(parent=None, current_version="1.0.0", settings=isolated_settings)
        shown = []
        monkeypatch.setattr(
            "glider.updater.QMessageBox.information",
            lambda *a, **k: shown.append("up-to-date"),
        )
        monkeypatch.setattr(
            UpdateChecker, "_show_prompt", lambda self, info: shown.append("prompt")
        )

        checker._silent = False
        checker._on_result(UpdateInfo("1.0.0", "https://x", ""))

        assert shown == ["up-to-date"]

    def test_silent_mode_shows_prompt_when_newer(
        self, qapp, isolated_settings, monkeypatch
    ) -> None:
        checker = UpdateChecker(parent=None, current_version="1.0.0", settings=isolated_settings)
        shown = []
        monkeypatch.setattr(UpdateChecker, "_show_prompt", lambda self, info: shown.append(info))

        checker._silent = True
        info = UpdateInfo("1.1.0", "https://x", "notes")
        checker._on_result(info)

        assert shown == [info]

    def test_silent_mode_respects_skipped_version(
        self, qapp, isolated_settings, monkeypatch
    ) -> None:
        # Simulate the user having previously clicked "Don't ask again" for 1.1.0.
        isolated_settings.setValue(SKIPPED_VERSION_KEY, "1.1.0")
        checker = UpdateChecker(parent=None, current_version="1.0.0", settings=isolated_settings)
        shown = []
        monkeypatch.setattr(UpdateChecker, "_show_prompt", lambda self, info: shown.append(info))

        checker._silent = True
        checker._on_result(UpdateInfo("1.1.0", "https://x", ""))

        assert shown == []  # suppressed

    def test_manual_mode_ignores_skipped_version(
        self, qapp, isolated_settings, monkeypatch
    ) -> None:
        # User asked "don't ask again" for 1.1.0 but then manually clicked
        # Help → Check for Updates. That counts as un-snoozing — the prompt
        # should appear so they can change their mind.
        isolated_settings.setValue(SKIPPED_VERSION_KEY, "1.1.0")
        checker = UpdateChecker(parent=None, current_version="1.0.0", settings=isolated_settings)
        shown = []
        monkeypatch.setattr(UpdateChecker, "_show_prompt", lambda self, info: shown.append(info))

        checker._silent = False
        checker._on_result(UpdateInfo("1.1.0", "https://x", ""))

        assert len(shown) == 1

    def test_skipped_version_suppresses_only_that_version(
        self, qapp, isolated_settings, monkeypatch
    ) -> None:
        isolated_settings.setValue(SKIPPED_VERSION_KEY, "1.1.0")
        checker = UpdateChecker(parent=None, current_version="1.0.0", settings=isolated_settings)
        shown = []
        monkeypatch.setattr(UpdateChecker, "_show_prompt", lambda self, info: shown.append(info))

        # Later release should still prompt.
        checker._silent = True
        checker._on_result(UpdateInfo("1.2.0", "https://x", ""))

        assert len(shown) == 1

    def test_checkout_behind_main_prompts(self, qapp, isolated_settings, monkeypatch) -> None:
        checker = UpdateChecker(parent=None, current_version="1.0.0", settings=isolated_settings)
        shown = []
        monkeypatch.setattr(UpdateChecker, "_show_prompt", lambda self, info: shown.append(info))
        checker._silent = True
        # Same version string: only the commit count matters for a checkout.
        checker._on_result(UpdateInfo("c2", "https://x", "", commits_behind=3))
        assert len(shown) == 1

    def test_dev_checkout_prompt_names_dev_and_pulls_dev(
        self, qapp, isolated_settings, monkeypatch
    ) -> None:
        checker = UpdateChecker(parent=None, current_version="1.0.0", settings=isolated_settings)
        texts, pulled = [], []

        # PySide6 ignores exec patched onto the class, so swap in a subclass
        # whose exec records the text instead of opening a modal box, and
        # which reports "Update now" (the default button) as clicked.
        class _Box(QMessageBox):
            def exec(self):
                texts.append(self.text())
                return 0

            def clickedButton(self):
                return self.defaultButton()

            @staticmethod
            def information(*args, **kwargs):
                return None

        monkeypatch.setattr("glider.updater.QMessageBox", _Box)
        monkeypatch.setattr(
            "glider.updater.pull_branch",
            lambda branch: pulled.append(branch) or (True, "ok"),
        )

        checker._show_prompt(UpdateInfo("d2", "https://x", "", commits_behind=2, branch="dev"))

        assert texts == ["2 new changes on dev since your copy."]
        assert pulled == ["dev"]

    def test_checkout_level_with_main_is_quiet(self, qapp, isolated_settings, monkeypatch) -> None:
        checker = UpdateChecker(parent=None, current_version="1.0.0", settings=isolated_settings)
        shown = []
        monkeypatch.setattr(UpdateChecker, "_show_prompt", lambda self, info: shown.append(info))
        checker._silent = True
        checker._on_result(UpdateInfo("c2", "https://x", "", commits_behind=0))
        assert shown == []

    def test_network_failure_silent_mode_stays_quiet(
        self, qapp, isolated_settings, monkeypatch
    ) -> None:
        checker = UpdateChecker(parent=None, current_version="1.0.0", settings=isolated_settings)
        shown = []
        monkeypatch.setattr(
            "glider.updater.QMessageBox.information",
            lambda *a, **k: shown.append("info"),
        )
        checker._silent = True
        checker._on_result(None)
        assert shown == []  # silent on failure at startup

    def test_network_failure_manual_mode_surfaces_message(
        self, qapp, isolated_settings, monkeypatch
    ) -> None:
        checker = UpdateChecker(parent=None, current_version="1.0.0", settings=isolated_settings)
        shown = []
        monkeypatch.setattr(
            "glider.updater.QMessageBox.information",
            lambda *a, **k: shown.append("info"),
        )
        checker._silent = False
        checker._on_result(None)
        assert shown == ["info"]


class TestUpdateCheckerAgain:
    """Help → Check for Updates after the startup check (LL-58).

    The checker held on to the startup check's thread after Qt had deleted it,
    so the manual check raised inside the menu action and showed nothing.
    """

    @staticmethod
    def _drain(qtbot, checker) -> None:
        qtbot.waitUntil(lambda: checker._thread is None, timeout=5000)

    def test_a_second_check_after_the_first_finished_still_answers(
        self, qtbot, isolated_settings, monkeypatch
    ) -> None:
        shown = []
        monkeypatch.setattr(
            "glider.updater.fetch_update",
            lambda: UpdateInfo("1.0.0", "https://x", ""),
        )
        monkeypatch.setattr(
            "glider.updater.QMessageBox.information", lambda *a, **k: shown.append(a[2])
        )
        checker = UpdateChecker(parent=None, current_version="1.0.0", settings=isolated_settings)

        checker.check(silent=True)
        self._drain(qtbot, checker)
        assert shown == []

        checker.check(silent=False)
        self._drain(qtbot, checker)
        assert len(shown) == 1 and "latest update" in shown[0]

    def test_a_manual_check_joining_a_silent_one_is_answered(
        self, qtbot, isolated_settings, monkeypatch
    ) -> None:
        import threading

        release = threading.Event()
        shown = []

        def slow_fetch():
            release.wait(5)
            return UpdateInfo("1.0.0", "https://x", "")

        monkeypatch.setattr("glider.updater.fetch_update", slow_fetch)
        monkeypatch.setattr(
            "glider.updater.QMessageBox.information", lambda *a, **k: shown.append(a[2])
        )
        checker = UpdateChecker(parent=None, current_version="1.0.0", settings=isolated_settings)
        checker.check(silent=True)
        checker.check(silent=False)  # while the startup check is still out
        release.set()
        self._drain(qtbot, checker)
        assert len(shown) == 1

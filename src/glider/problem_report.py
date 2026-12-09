"""A pre-filled GitHub issue for "Report a problem" (LL-48).

Builds the text -- GLIDER version, OS, the ``glider doctor`` report and the
end of this launch's log -- and the ``issues/new`` URL that carries it. Nothing
is sent from here: the GUI shows the text for the user to review and edit, and
only opens the browser when they confirm, and GitHub then shows it once more
before anything is filed.

A URL has a practical length limit (GitHub rejects much past 8 KB), so the body
is cut to keep the whole URL under :data:`URL_LIMIT`: the oldest log lines go
first, because the newest are nearest the problem.

No Qt here, so it can be tested without a display.
"""

from __future__ import annotations

import contextlib
import io
import platform
import sys
from urllib.parse import quote, urlencode

REPO = "LaingLab/GLIDER"
NEW_ISSUE_URL = f"https://github.com/{REPO}/issues/new"

#: Longest URL handed to the browser.
URL_LIMIT = 7000

#: Lines of the log put in the report.
LOG_LINES = 50

TRUNCATED = "[... truncated to fit in a link; the full log is in the file named above ...]"

_DESCRIBE = "<!-- What were you doing, what did you expect, and what happened instead? -->\n"


def glider_version() -> str:
    try:
        from glider._version import __version__

        return __version__
    except Exception:  # noqa: BLE001 - a report must not fail on this
        return "unknown"


def os_description() -> str:
    return f"{platform.system()} {platform.release()} ({platform.version()}; {platform.machine()})"


def doctor_output() -> str:
    """What ``glider doctor`` prints, captured in-process."""
    from glider.env_doctor import run_doctor

    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            run_doctor()
    except Exception as e:  # noqa: BLE001 - report what we have
        buffer.write(f"\n(doctor stopped: {e.__class__.__name__}: {e})\n")
    return buffer.getvalue().rstrip("\n")


def _section(title: str, text: str) -> str:
    return f"### {title}\n\n```\n{text}\n```\n"


def build_body(
    *,
    summary: str | None = None,
    doctor: str | None = None,
    log_tail: str | None = None,
    log_path: str | None = None,
    title: str = "",
    limit: int = URL_LIMIT,
) -> str:
    """The issue body, already cut so that :func:`issue_url` fits in *limit*.

    *doctor* and *log_tail* default to the live doctor report and the end of
    this launch's log.
    """
    from glider import log_files

    if doctor is None:
        doctor = doctor_output()
    if log_path is None:
        current = log_files.current_log_file()
        log_path = str(current) if current is not None else "(no log file this launch)"
    if log_tail is None:
        log_tail = log_files.tail(lines=LOG_LINES)

    head = _DESCRIBE + "\n"
    if summary:
        head += _section("Error", summary)
    head += (
        "### Environment\n\n"
        f"- GLIDER: {glider_version()}\n"
        f"- OS: {os_description()}\n"
        f"- Python: {sys.version.split()[0]}\n"
        f"- Log file: `{log_path}`\n\n"
    )
    head += _section("glider doctor", doctor)

    lines = log_tail.splitlines() if log_tail else []

    def assemble(kept: list[str], cut: bool) -> str:
        text = "\n".join(([TRUNCATED] if cut else []) + kept) or "(log is empty)"
        return head + _section(f"Last {len(kept)} log lines", text)

    body = assemble(lines, cut=False)
    if len(issue_url(title, body, limit=None)) <= limit:
        return body
    # Drop the oldest lines until it fits (bisect: some lines are long).
    lo, hi = 0, len(lines)
    while lo < hi:
        mid = (lo + hi) // 2
        if len(issue_url(title, assemble(lines[mid:], cut=True), limit=None)) <= limit:
            hi = mid
        else:
            lo = mid + 1
    body = assemble(lines[lo:], cut=True)
    # Even no log at all may not fit (a huge doctor report); issue_url's own
    # cut then keeps the start.
    return body


def _url(title: str, body: str) -> str:
    query = urlencode({"title": title, "body": body}, quote_via=quote)
    return f"{NEW_ISSUE_URL}?{query}"


def issue_url(title: str, body: str, *, limit: int | None = URL_LIMIT) -> str:
    """The ``issues/new`` URL for *title* and *body*, at most *limit* long.

    The user may have pasted more into the review dialog than fits; the end of
    the body is cut, with a marker, rather than the browser being handed a URL
    GitHub refuses.
    """
    url = _url(title, body)
    if limit is None or len(url) <= limit:
        return url
    marker = "\n\n" + TRUNCATED
    lo, hi = 0, len(body)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(_url(title, body[:mid] + marker)) <= limit:
            lo = mid
        else:
            hi = mid - 1
    return _url(title, body[:lo] + marker)

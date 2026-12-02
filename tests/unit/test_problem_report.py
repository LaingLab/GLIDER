"""The pre-filled GitHub issue behind Help -> Report a problem (LL-48)."""

from __future__ import annotations

from urllib.parse import parse_qs, urlsplit

from glider import problem_report
from glider.problem_report import TRUNCATED, URL_LIMIT, build_body, issue_url


def _fields(url: str) -> dict[str, str]:
    parts = urlsplit(url)
    assert f"{parts.scheme}://{parts.netloc}{parts.path}" == (
        "https://github.com/LaingLab/GLIDER/issues/new"
    )
    return {k: v[0] for k, v in parse_qs(parts.query, keep_blank_values=True).items()}


def test_the_body_carries_version_os_doctor_and_log(monkeypatch):
    monkeypatch.setattr(problem_report, "glider_version", lambda: "9.9.9")
    body = build_body(
        summary="RuntimeError: boom",
        doctor="GLIDER 9.9.9 doctor\n  [ ok ] Core",
        log_tail="line one\nline two",
        log_path="/logs/glider-1.log",
    )
    assert "GLIDER: 9.9.9" in body
    assert "- OS: " in body
    assert "[ ok ] Core" in body
    assert "line one\nline two" in body
    assert "RuntimeError: boom" in body
    assert "/logs/glider-1.log" in body
    assert TRUNCATED not in body


def test_a_long_log_is_cut_from_the_oldest_end_to_fit_the_url():
    log = "\n".join(f"2026-12-01 line {i:03d} " + "x" * 150 for i in range(50))
    body = build_body(doctor="doctor", log_tail=log, log_path="p", title="t")
    url = issue_url("t", body)
    assert len(url) <= URL_LIMIT
    assert _fields(url)["body"] == body  # it fit without issue_url's own cut
    assert "line 049" in body  # the newest line is kept...
    assert "line 000" not in body  # ...the oldest went
    assert TRUNCATED in body


def test_the_live_doctor_and_log_are_used_by_default(monkeypatch):
    monkeypatch.setattr(problem_report, "doctor_output", lambda: "DOCTOR REPORT")
    monkeypatch.setattr("glider.log_files.tail", lambda lines=50: "LAST LOG LINE")
    body = build_body()
    assert "DOCTOR REPORT" in body and "LAST LOG LINE" in body


def test_doctor_output_is_captured_not_printed(capsys, monkeypatch):
    monkeypatch.setattr("glider.env_doctor.run_doctor", lambda: print("doctor says hi") or 0)
    assert problem_report.doctor_output() == "doctor says hi"
    assert capsys.readouterr().out == ""


def test_issue_url_round_trips_and_cuts_what_the_user_added():
    small = issue_url("Crash & burn?", "a=b&c #1\nnewline")
    assert _fields(small) == {"title": "Crash & burn?", "body": "a=b&c #1\nnewline"}

    huge = "y" * 20000
    url = issue_url("t", huge)
    assert len(url) <= URL_LIMIT
    body = _fields(url)["body"]
    assert body.startswith("yyy") and body.endswith(TRUNCATED)

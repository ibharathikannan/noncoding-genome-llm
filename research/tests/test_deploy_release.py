"""deploy_release's stale-image guard.

The guard refuses a deploy, so the cost of a false positive is a blocked
release and the cost of a false negative is a model the container cannot
load. Both halves are worth a test: the timestamp parser, because ACR and
git disagree on format, and the fail-safe, because a refusal must never
come from the check's own uncertainty.
"""

import sys
from datetime import timezone
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import deploy_release as dr  # noqa: E402


@pytest.mark.parametrize("text, expect", [
    # ACR emits seven fractional digits; fromisoformat accepts three or six.
    ("2026-12-07T11:19:50.2067119Z", "2026-12-07T11:19:50.206711+00:00"),
    ("2026-12-07T11:19:50.206Z", "2026-12-07T11:19:50.206000+00:00"),
    ("2026-12-07T11:19:50Z", "2026-12-07T11:19:50+00:00"),
    # git --format=%cI gives a local offset, not Z.
    ("2026-12-07T18:44:03+08:00", "2026-12-07T18:44:03+08:00"),
])
def test_as_utc_parses_both_sources(text, expect):
    assert dr._as_utc(text).isoformat() == expect


def test_as_utc_is_comparable_across_offsets():
    """The whole point: a git local time against an ACR UTC time."""
    package = dr._as_utc("2026-12-07T18:44:03+08:00")   # 10:44:03Z
    image = dr._as_utc("2026-12-07T11:19:50.2067119Z")
    assert package < image
    assert package.tzinfo is not None and image.tzinfo is not None


def test_naive_timestamp_is_treated_as_utc():
    assert dr._as_utc("2026-12-07T11:19:50").tzinfo is timezone.utc


def test_guard_fails_safe_when_the_registry_cannot_be_read(monkeypatch):
    """No image timestamp means no refusal: uncertainty must not block."""
    monkeypatch.setattr(dr, "_az", lambda args: None)
    assert dr._package_changed_after_image("sub", "reg", "repo") is None

    monkeypatch.setattr(dr, "_az", lambda args: "   ")
    assert dr._package_changed_after_image("sub", "reg", "repo") is None


def test_guard_reports_a_package_newer_than_the_image(monkeypatch):
    monkeypatch.setattr(dr, "_az", lambda args: "2026-01-01T00:00:00Z")

    class _R:
        returncode = 0
        stdout = "2026-06-01T00:00:00+00:00"

    monkeypatch.setattr(dr.subprocess, "run", lambda *a, **k: _R())
    stale = dr._package_changed_after_image("sub", "reg", "repo")
    assert stale == ("2026-06-01T00:00:00+00:00", "2026-01-01T00:00:00Z")


def test_guard_is_quiet_when_the_image_is_newer(monkeypatch):
    monkeypatch.setattr(dr, "_az", lambda args: "2026-06-01T00:00:00Z")

    class _R:
        returncode = 0
        stdout = "2026-01-01T00:00:00+00:00"

    monkeypatch.setattr(dr.subprocess, "run", lambda *a, **k: _R())
    assert dr._package_changed_after_image("sub", "reg", "repo") is None

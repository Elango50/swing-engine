from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from run_cloud_scan import _resolve_mode

IST = ZoneInfo("Asia/Kolkata")


@pytest.mark.parametrize(
    ("scheduled_cron", "expected_mode"),
    [
        ("35 9 * * 1-5", "live"),
        ("30 10 * * 1-5", "eod"),
    ],
)
def test_scheduled_crons_select_the_intended_scan_mode(
    monkeypatch: pytest.MonkeyPatch,
    scheduled_cron: str,
    expected_mode: str,
) -> None:
    monkeypatch.delenv("SWING_SCAN_MODE", raising=False)
    monkeypatch.setenv("SWING_SCHEDULED_CRON", scheduled_cron)

    assert _resolve_mode(None, datetime(2026, 12, 4, 16, 0, tzinfo=IST)) == expected_mode


def test_manual_scan_mode_overrides_scheduled_cron(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SWING_SCAN_MODE", "live")
    monkeypatch.setenv("SWING_SCHEDULED_CRON", "30 10 * * 1-5")

    assert _resolve_mode(None, datetime(2026, 12, 4, 16, 0, tzinfo=IST)) == "live"


def test_scan_mode_rejects_unsupported_times() -> None:
    with pytest.raises(ValueError, match="Set --mode"):
        _resolve_mode(None, datetime(2026, 12, 4, 12, 0, tzinfo=IST))

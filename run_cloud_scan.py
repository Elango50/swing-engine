"""Scheduled read-only scanner entry point for GitHub Actions."""

import argparse
import os
from datetime import datetime, time
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

from core.scanner import scan_nifty100, send_telegram_alert
from core.upstox_service import UpstoxAPIError, UpstoxService

IST = ZoneInfo("Asia/Kolkata")
SCAN_CRONS = {
    "35 9 * * 1-5": "live",
    "30 10 * * 1-5": "eod",
}


def _resolve_mode(requested_mode: str | None, now: datetime) -> Literal["live", "eod"]:
    mode = requested_mode or os.getenv("SWING_SCAN_MODE", "")
    if not mode:
        mode = SCAN_CRONS.get(os.getenv("SWING_SCHEDULED_CRON", ""))
    if mode:
        if mode not in ("live", "eod"):
            raise ValueError(f"Unknown scan mode: {mode}. Expected 'live' or 'eod'.")
        return "live" if mode == "live" else "eod"

    local_time = now.astimezone(IST).time()
    if time(15, 0) <= local_time <= time(15, 25):
        return "live"
    if local_time >= time(15, 30):
        return "eod"
    raise ValueError("Set --mode live/eod or run between the supported 3:00–3:25 PM and post-close windows.")


def main(requested_mode: str | None = None) -> int:
    load_dotenv(Path(__file__).resolve().parent / ".env")
    now = datetime.now(IST)
    try:
        mode = _resolve_mode(requested_mode, now)
        access_token = os.getenv("UPSTOX_ANALYTICS_TOKEN") or os.getenv("UPSTOX_ACCESS_TOKEN")
        service = UpstoxService(access_token) if access_token else None
        if service is None and mode == "live":
            raise UpstoxAPIError(
                "The 3:05 PM live scan requires UPSTOX_ANALYTICS_TOKEN or UPSTOX_ACCESS_TOKEN."
            )
        if service is None:
            print("Upstox token unavailable; using Yahoo Finance history.")

        candidates, failures, funnel = scan_nifty100(
            service,
            trade_capital=25_000,
            confirmed_at=now,
            mode=mode,
        )
        print(
            "SCAN FUNNEL: "
            f"Loaded {funnel.loaded} -> Gate 1 {funnel.gate1_regime} -> "
            f"Gate 2 {funnel.gate2_stage2} -> Gate 3 {funnel.gate3_pullback} -> "
            f"Gate 4 {funnel.gate4_rr_fees}"
        )
        print(
            "GATE 1 DETAILS: "
            f"Nifty 50 close={funnel.nifty50_close if funnel.nifty50_close is not None else 'N/A'}, "
            f"50-DMA={funnel.nifty50_sma50 if funnel.nifty50_sma50 is not None else 'N/A'}, "
            f"distribution days/25={funnel.distribution_days_25 if funnel.distribution_days_25 is not None else 'N/A'}"
        )
        for failure in failures:
            print(f"SCAN WARNING: {failure}")
        if not candidates:
            print(f"No Nifty 100 symbols passed all four hard gates in {mode} mode.")
            return 0

        token = os.getenv("TELEGRAM_BOT_TOKEN", "")
        chat_id = os.getenv("TELEGRAM_CHAT_ID", "")
        if not token or not chat_id:
            raise ValueError(
                "Qualifying setups were found, but TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are required to send them."
            )
        for candidate in candidates:
            send_telegram_alert(candidate, token=token, chat_id=chat_id)
            print(f"Telegram review ticket sent: {candidate['symbol']}")
        return 0
    except (ValueError, RuntimeError, UpstoxAPIError) as exc:
        print(f"SCAN FAILED: {exc}")
        return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the read-only Nifty 100 four-gate scanner.")
    parser.add_argument("--mode", choices=("live", "eod"), help="Confirmation mode; defaults to workflow/time.")
    arguments = parser.parse_args()
    raise SystemExit(main(arguments.mode))

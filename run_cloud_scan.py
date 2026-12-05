"""Scheduled read-only scanner entry point for GitHub Actions."""

import os
from datetime import datetime
from datetime import time as clock_time
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

from core.portfolio import available_slots, load_slots_state
from core.scanner import scan_nifty100, send_telegram_alert
from core.upstox_service import UpstoxService

IST = ZoneInfo("Asia/Kolkata")


def main() -> int:
    load_dotenv()
    state = load_slots_state()
    free_slots = available_slots(state)
    if free_slots == 0:
        print("All delivery slots are occupied; 0 daily checks needed and no alerts will be sent.")
        return 0

    now = datetime.now(IST)
    if now.weekday() >= 5:
        print("Weekend: weekday scan skipped.")
        return 0
    if not clock_time(15, 0) <= now.time() <= clock_time(15, 25):
        print("Outside the 3:00–3:25 PM IST confirmation window; post-close run will not generate new entry alerts.")
        return 0

    access_token = os.getenv("UPSTOX_ANALYTICS_TOKEN") or os.getenv("UPSTOX_ACCESS_TOKEN")
    service = UpstoxService(access_token) if access_token else None
    if service is None:
        print("Upstox token unavailable; using Yahoo Finance daily history.")
    candidates, failures = scan_nifty100(state, service, confirmed_at=now)
    for failure in failures:
        print(f"SCAN WARNING: {failure}")
    if not candidates:
        print("No Nifty 100 symbols passed all four hard gates.")
        return 0

    token = os.getenv("TELEGRAM_BOT_TOKEN", "")
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "")
    for candidate in candidates:
        if token and chat_id:
            send_telegram_alert(candidate, token=token, chat_id=chat_id)
            print(f"Telegram alert sent: {candidate['symbol']}")
        else:
            print(f"ALERT NOT SENT: Telegram credentials are missing for {candidate['symbol']}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

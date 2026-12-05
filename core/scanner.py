"""Nifty 100 read-only scan and Telegram notification helpers."""

from datetime import datetime
from typing import Any

import pandas as pd
import requests

from core.costs import minimum_target_for_rr
from core.gates import evaluate_gates, evaluate_market_regime
from core.portfolio import available_slots
from core.upstox_service import UpstoxService, nifty100_instrument_map

NIFTY50_KEY = "NSE_INDEX|Nifty 50"


def scan_nifty100(
    state: dict[str, Any],
    service: UpstoxService,
    *,
    confirmed_at: datetime | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Scan only when a cash slot is free and the market-regime gate is open."""
    capacity = available_slots(state)
    if capacity == 0:
        return [], []

    nifty_history = service.historical_candles(NIFTY50_KEY)
    regime = evaluate_market_regime(nifty_history)
    if not regime.passed:
        return [], [f"Global Gate 1 closed: {'; '.join(regime.reasons)}"]
    mapping = nifty100_instrument_map()
    candidates: list[dict[str, Any]] = []
    failures: list[str] = []
    slot_capital = float(state["slot_capital"])
    for symbol, instrument_key in mapping.items():
        try:
            history = service.historical_candles(instrument_key)
            entry = float(history["close"].iloc[-1])
            stop = entry * 0.96
            target = minimum_target_for_rr(slot_capital, entry, stop)
            gates = evaluate_gates(
                history,
                nifty_history,
                entry_price=entry,
                stop_price=stop,
                target_price=target,
                confirmed_at=confirmed_at,
                slot_capital=slot_capital,
            )
        except (ValueError, RuntimeError) as exc:
            failures.append(f"{symbol}: {exc}")
            continue
        if all(gate.passed for gate in gates):
            candidates.append(
                {
                    "symbol": symbol,
                    "instrument_key": instrument_key,
                    "entry_price": entry,
                    "stop_price": stop,
                    "target_price": target,
                    "gates": gates,
                    "history": history,
                }
            )
    return candidates[:capacity], failures


def send_telegram_alert(candidate: dict[str, Any], *, token: str, chat_id: str, timeout: float = 10.0) -> None:
    if not token or not chat_id:
        raise ValueError("Both TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are required to send alerts.")
    text = (
        f"4-Gate Nifty 100 delivery setup: {candidate['symbol']}\n"
        f"Entry reference ₹{candidate['entry_price']:.2f} | "
        f"Stop ₹{candidate['stop_price']:.2f} | Target hurdle ₹{candidate['target_price']:.2f}\n"
        "All four deterministic gates passed. Advisory only; no order was placed."
    )
    try:
        response = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": text},
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        status = exc.response.status_code if exc.response is not None else None
        detail = f"HTTP {status}" if status is not None else type(exc).__name__
        raise RuntimeError(f"Telegram alert request failed ({detail}); verify credentials and network.") from None
    except ValueError:
        raise RuntimeError("Telegram returned an invalid response; verify the bot configuration.") from None
    if not payload.get("ok"):
        raise RuntimeError(f"Telegram rejected the alert: {payload}")

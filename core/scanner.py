"""Nifty 100 read-only scan and Telegram notification helpers."""

from datetime import datetime, time
from typing import Any
from zoneinfo import ZoneInfo

import requests

from core.costs import minimum_target_for_rr
from core.gates import evaluate_gates, evaluate_market_regime
from core.market_data import (
    HistoryResult,
    apply_live_quote,
    fetch_nifty100_symbols,
    load_daily_history,
    resolve_instrument_keys,
)
from core.portfolio import available_slots
from core.upstox_service import UpstoxAPIError, UpstoxService

NIFTY50_KEY = "NSE_INDEX|Nifty 50"
NIFTY100_SYMBOL = "^NSEI"
IST = ZoneInfo("Asia/Kolkata")


def scan_nifty100(
    state: dict[str, Any],
    service: UpstoxService | None = None,
    *,
    confirmed_at: datetime | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Scan only when a cash slot is free and the market-regime gate is open."""
    capacity = available_slots(state)
    if capacity == 0:
        return [], []

    index = load_daily_history(NIFTY100_SYMBOL, instrument_key=NIFTY50_KEY, years=2, upstox=service)
    nifty_history = index.history
    symbols = fetch_nifty100_symbols()
    try:
        mapping = resolve_instrument_keys(service)
    except UpstoxAPIError as exc:
        mapping = {}
        failures = [f"Upstox instrument map unavailable; Yahoo Finance fallback will be used: {exc}"]
    else:
        failures = []
    histories: dict[str, tuple[Any, str | None] | None] = {}
    for symbol in symbols:
        instrument_key = mapping.get(symbol)
        try:
            result = load_daily_history(symbol, instrument_key=instrument_key, years=2, upstox=service)
        except (ValueError, RuntimeError) as exc:
            failures.append(f"{symbol}: {exc}")
            continue
        histories[symbol] = (result, instrument_key)

    confirmation = confirmed_at or datetime.now(IST)
    if confirmation.tzinfo is None:
        confirmation = confirmation.replace(tzinfo=IST)
    local_confirmation = confirmation.astimezone(IST)
    quotes_applied = False
    gate_confirmation = confirmation
    if service is not None and mapping and time(15, 0) <= local_confirmation.time() <= time(15, 25):
        quote_confirmation = datetime.now(IST)
        if not time(15, 0) <= quote_confirmation.time() <= time(15, 25):
            raise ValueError("The scan completed data loading outside the live 3:00–3:25 PM IST confirmation window.")
        quote_keys = [NIFTY50_KEY] + [
            instrument_key
            for _, instrument_key in histories.values()
            if instrument_key is not None
        ]
        quotes = service.quotes(quote_keys)
        quote_confirmation = datetime.now(IST)
        if not time(15, 0) <= quote_confirmation.time() <= time(15, 25):
            raise ValueError("Upstox quotes arrived outside the live 3:00–3:25 PM IST confirmation window.")
        quote_by_instrument = {
            str(payload.get("instrument_token", "")): payload
            for payload in quotes.values()
            if payload.get("instrument_token")
        }
        index_quote = quote_by_instrument.get(NIFTY50_KEY)
        if index_quote is None:
            raise UpstoxAPIError("Upstox returned no current-session Nifty 50 quote for Gate 1 confirmation.")
        nifty_history = apply_live_quote(nifty_history, index_quote, observed_at=quote_confirmation)
        for symbol, position in histories.items():
            if position is None:
                continue
            result, instrument_key = position
            if instrument_key is None:
                continue
            quote = quote_by_instrument.get(instrument_key)
            if quote is None:
                failures.append(f"{symbol}: no Upstox full-market quote returned for confirmation.")
                histories[symbol] = None
                continue
            try:
                updated_history = apply_live_quote(result.history, quote, observed_at=quote_confirmation)
            except ValueError as exc:
                failures.append(f"{symbol}: live quote rejected: {exc}")
                histories[symbol] = None
                continue
            histories[symbol] = (
                HistoryResult(updated_history, f"{result.source} + live Upstox quote"),
                instrument_key,
            )
        quotes_applied = True
        gate_confirmation = quote_confirmation

    regime = evaluate_market_regime(nifty_history)
    if not regime.passed:
        return [], failures + [f"Global Gate 1 closed using {index.source}: {'; '.join(regime.reasons)}"]

    candidates: list[dict[str, Any]] = []
    slot_capital = float(state["slot_capital"])
    for symbol, position in histories.items():
        if position is None:
            continue
        result, instrument_key = position
        history = result.history
        try:
            entry = float(history["close"].iloc[-1])
            stop = entry * 0.96
            target = minimum_target_for_rr(slot_capital, entry, stop)
            gates = evaluate_gates(
                history,
                nifty_history,
                entry_price=entry,
                stop_price=stop,
                target_price=target,
                confirmed_at=gate_confirmation,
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
                    "data_source": result.source,
                    "market_data_source": f"{index.source} + live Upstox quote" if quotes_applied else index.source,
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

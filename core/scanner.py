"""Nifty 100 read-only scan and Telegram notification helpers."""

from datetime import datetime, time
from typing import Any, Literal
from zoneinfo import ZoneInfo

import requests

from core.costs import estimate_delivery_costs, minimum_target_for_rr, position_metrics
from core.gates import GateResult, ScanFunnel, atr_series, evaluate_gates, evaluate_market_regime
from core.data_loader import (
    HistoryResult,
    apply_live_quote,
    fetch_nifty100_symbols,
    load_daily_histories,
    resolve_instrument_keys,
)
from core.upstox_service import UpstoxAPIError, UpstoxService

NIFTY50_KEY = "NSE_INDEX|Nifty 50"
NIFTY100_SYMBOL = "^NSEI"
IST = ZoneInfo("Asia/Kolkata")


def _funnel_from_regime(loaded: int, regime: GateResult) -> ScanFunnel:
    metrics = regime.metrics
    return ScanFunnel(
        loaded=loaded,
        gate1_regime="PASS" if regime.passed else "FAIL",
        nifty50_close=metrics.get("nifty50_close"),
        nifty50_sma50=metrics.get("nifty50_sma50"),
        distribution_days_25=metrics.get("distribution_days_25"),
    )


def scan_nifty100(
    service: UpstoxService | None = None,
    *,
    trade_capital: float = 25_000,
    confirmed_at: datetime | None = None,
    mode: Literal["live", "eod"] | None = None,
) -> tuple[list[dict[str, Any]], list[str], ScanFunnel]:
    """Scan the full universe and return candidates, warnings, and gate funnel counts."""
    if trade_capital <= 0:
        raise ValueError("trade_capital must be positive.")
    confirmation = confirmed_at or datetime.now(IST)
    if confirmation.tzinfo is None:
        confirmation = confirmation.replace(tzinfo=IST)
    local_confirmation = confirmation.astimezone(IST)
    live_window = time(15, 0) <= local_confirmation.time() <= time(15, 25)
    if mode is None:
        if live_window:
            mode = "live"
        elif local_confirmation.time() >= time(15, 30):
            mode = "eod"
        else:
            raise ValueError("Scans are supported from 3:00–3:25 PM IST or after 3:30 PM IST.")
    if mode == "live" and not live_window:
        raise ValueError("Live scans require the 3:00–3:25 PM IST confirmation window.")
    if mode == "eod" and local_confirmation.time() < time(15, 30):
        raise ValueError("End-of-day scans require a confirmation time at or after 3:30 PM IST.")
    if mode == "live" and service is None:
        raise UpstoxAPIError(
            "Live scans require an Upstox token for fresh current-session quotes; "
            "refusing to qualify symbols from historical-only data."
        )

    symbols = fetch_nifty100_symbols()
    try:
        mapping = resolve_instrument_keys(service)
    except UpstoxAPIError as exc:
        if mode == "live":
            raise UpstoxAPIError(
                f"Live scan cannot continue without the Upstox Nifty 100 instrument map: {exc}"
            ) from exc
        mapping = {}
        failures = [f"Upstox instrument map unavailable; Yahoo Finance fallback will be used: {exc}"]
    else:
        failures = []
    if mode == "live" and not mapping:
        raise UpstoxAPIError(
            "Live scan cannot continue without Upstox instrument keys for current-session quote confirmation."
        )
    instrument_keys = {symbol: key for symbol, key in mapping.items()}
    instrument_keys[NIFTY100_SYMBOL] = NIFTY50_KEY
    histories, history_failures = load_daily_histories(
        [NIFTY100_SYMBOL, *symbols],
        instrument_keys=instrument_keys,
        years=2,
        upstox=service,
    )
    loaded = len({symbol for symbol in symbols if symbol in histories})
    index = histories.get(NIFTY100_SYMBOL)
    if index is None:
        reason = history_failures.get(NIFTY100_SYMBOL, "No Nifty 50 daily history returned.")
        raise RuntimeError(f"Nifty 50 history is required for a valid scan: {reason}")
    nifty_history = index.history
    for symbol in symbols:
        if symbol in history_failures:
            failures.append(f"{symbol}: {history_failures[symbol]}")

    if mode == "eod" and index.history.index[-1].date() != local_confirmation.date():
        raise RuntimeError("Nifty 50 has no completed daily candle for the current IST session.")

    histories_by_symbol: dict[str, tuple[HistoryResult, str | None] | None] = {
        symbol: (histories[symbol], mapping.get(symbol))
        for symbol in symbols
        if symbol in histories
    }
    if mode == "eod":
        for symbol, position in list(histories_by_symbol.items()):
            if position is not None and position[0].history.index[-1].date() != local_confirmation.date():
                failures.append(f"{symbol}: no completed daily candle for the current IST session.")
                histories_by_symbol[symbol] = None

    quotes_applied = False
    gate_confirmation = confirmation
    if mode == "live" and service is not None and mapping:
        quote_confirmation = datetime.now(IST)
        if not time(15, 0) <= quote_confirmation.time() <= time(15, 25):
            raise ValueError("The scan completed data loading outside the live 3:00–3:25 PM IST confirmation window.")
        quote_keys = [NIFTY50_KEY] + [
            position[1]
            for position in histories_by_symbol.values()
            if position is not None and position[1] is not None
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
        for symbol, position in histories_by_symbol.items():
            if position is None:
                continue
            result, instrument_key = position
            if instrument_key is None:
                failures.append(f"{symbol}: no Upstox instrument key; live quote confirmation is unavailable.")
                histories_by_symbol[symbol] = None
                continue
            quote = quote_by_instrument.get(instrument_key)
            if quote is None:
                failures.append(f"{symbol}: no Upstox full-market quote returned for confirmation.")
                histories_by_symbol[symbol] = None
                continue
            try:
                updated_history = apply_live_quote(result.history, quote, observed_at=quote_confirmation)
            except ValueError as exc:
                failures.append(f"{symbol}: live quote rejected: {exc}")
                histories_by_symbol[symbol] = None
                continue
            histories_by_symbol[symbol] = (
                HistoryResult(updated_history, f"{result.source} + live Upstox quote"),
                instrument_key,
            )
        quotes_applied = True
        gate_confirmation = quote_confirmation

    include_current_session = mode == "eod" or quotes_applied
    regime = evaluate_market_regime(nifty_history, include_current_session=include_current_session)
    funnel = _funnel_from_regime(loaded, regime)
    if not regime.passed:
        return (
            [],
            failures + [f"Global Gate 1 closed using {index.source}: {'; '.join(regime.reasons)}"],
            funnel,
        )

    candidates: list[dict[str, Any]] = []
    gate2_stage2 = 0
    gate3_pullback = 0
    gate4_rr_fees = 0
    for symbol, position in histories_by_symbol.items():
        if position is None:
            continue
        result, instrument_key = position
        history = result.history
        try:
            entry = float(history["close"].iloc[-1])
            stop = entry * 0.96
            target = max(entry * 1.085, minimum_target_for_rr(trade_capital, entry, stop))
            metrics = position_metrics(trade_capital, entry, stop, target)
            atr14 = float(atr_series(history).iloc[-1])
            if atr14 <= 0:
                raise ValueError("ATR(14) must be positive to calculate the trailing gap.")
            gates = evaluate_gates(
                history,
                nifty_history,
                entry_price=entry,
                stop_price=stop,
                target_price=target,
                confirmed_at=gate_confirmation,
                require_confirmation_window=mode == "live",
                include_current_session=include_current_session,
                trade_capital=trade_capital,
            )
        except (ValueError, RuntimeError) as exc:
            failures.append(f"{symbol}: {exc}")
            continue
        if gates[0].passed and gates[1].passed:
            gate2_stage2 += 1
            if gates[2].passed:
                gate3_pullback += 1
                if gates[3].passed:
                    gate4_rr_fees += 1
        if all(gate.passed for gate in gates):
            candidates.append(
                {
                    "symbol": symbol,
                    "instrument_key": instrument_key,
                    "entry_price": entry,
                    "stop_price": stop,
                    "target_price": target,
                    "trade_capital": trade_capital,
                    "quantity": int(metrics["quantity"]),
                    "allocated_cash": float(metrics["allocated_cash"]),
                    "trailing_gap": 2.0 * atr14,
                    "estimated_costs": estimate_delivery_costs(entry, target, int(metrics["quantity"])).total,
                    "net_profit_at_target": float(metrics["net_reward"]),
                    "net_reward_to_risk": float(metrics["net_reward_to_risk"]),
                    "confirmation_mode": mode,
                    "gates": gates,
                    "history": history,
                    "data_source": result.source,
                    "market_data_source": (
                        f"{index.source} + live Upstox quote" if quotes_applied else index.source
                    ),
                }
            )
    funnel = ScanFunnel(
        loaded=loaded,
        gate1_regime=funnel.gate1_regime,
        nifty50_close=funnel.nifty50_close,
        nifty50_sma50=funnel.nifty50_sma50,
        distribution_days_25=funnel.distribution_days_25,
        gate2_stage2=gate2_stage2,
        gate3_pullback=gate3_pullback,
        gate4_rr_fees=gate4_rr_fees,
    )
    return candidates, failures, funnel


def send_telegram_alert(candidate: dict[str, Any], *, token: str, chat_id: str, timeout: float = 10.0) -> None:
    if not token or not chat_id:
        raise ValueError("Both TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are required to send alerts.")
    text = (
        f"4-Gate Nifty 100 delivery setup: {candidate['symbol']}\n"
        f"Trade capital ₹{candidate['trade_capital']:.2f} | "
        f"Qty {candidate['quantity']} | Entry ₹{candidate['entry_price']:.2f}\n"
        f"Initial SL ₹{candidate['stop_price']:.2f} | "
        f"2.0× ATR trailing gap ₹{candidate['trailing_gap']:.2f} (activates at +6%) | "
        f"Target ₹{candidate['target_price']:.2f}\n"
        f"Est. round-trip fees ₹{candidate['estimated_costs']:.2f} | "
        f"Net profit at target ₹{candidate['net_profit_at_target']:.2f} | "
        f"Net R:R {candidate['net_reward_to_risk']:.2f}:1\n"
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

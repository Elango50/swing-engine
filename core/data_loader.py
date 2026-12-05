"""Automatic OHLCV retrieval from Upstox with Yahoo Finance fallback."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yfinance as yf
from curl_cffi.requests.exceptions import RequestException as YahooRequestException

from core.gates import normalize_ohlcv
from core.upstox_service import UpstoxAPIError, UpstoxService

IST = ZoneInfo("Asia/Kolkata")
YAHOO_UNIVERSE_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty100list.csv"


@dataclass(frozen=True)
class HistoryResult:
    history: pd.DataFrame
    source: str


def yahoo_ticker(symbol: str) -> str:
    normalized = symbol.strip().upper()
    return normalized if normalized.startswith("^") else f"{normalized}.NS"


def _extract_yahoo_history(data: pd.DataFrame, ticker: str) -> pd.DataFrame:
    history = data
    if isinstance(data.columns, pd.MultiIndex):
        matching_level = next(
            (level for level in range(data.columns.nlevels) if ticker in data.columns.get_level_values(level)),
            None,
        )
        if matching_level is None:
            raise RuntimeError(f"Yahoo Finance batch omitted {ticker}.")
        history = data.xs(ticker, axis=1, level=matching_level, drop_level=True)
    if history.empty:
        raise RuntimeError(f"Yahoo Finance returned no daily candles for {ticker}.")
    history.columns = [str(column).strip().lower().replace(" ", "_") for column in history.columns]
    required = {"open", "high", "low", "close", "volume"}
    if not required.issubset(history.columns):
        raise RuntimeError(f"Yahoo Finance history for {ticker} is missing OHLCV columns.")
    if isinstance(history.index, pd.DatetimeIndex) and history.index.tz is not None:
        history.index = history.index.tz_convert(IST).tz_localize(None)
    return normalize_ohlcv(history[["open", "high", "low", "close", "volume"]])


def fetch_yahoo_history_batch(
    symbols: list[str] | tuple[str, ...],
    *,
    years: int = 5,
    auto_adjust: bool = False,
    timeout: int = 20,
) -> dict[str, pd.DataFrame]:
    if not 1 <= years <= 10:
        raise ValueError("Yahoo Finance lookback must be between 1 and 10 years.")
    normalized_symbols = list(dict.fromkeys(symbol.strip().upper() for symbol in symbols if symbol.strip()))
    if not normalized_symbols:
        raise ValueError("At least one symbol is required for Yahoo Finance history.")
    tickers = {symbol: yahoo_ticker(symbol) for symbol in normalized_symbols}
    try:
        data = yf.download(
            tickers=list(tickers.values()),
            period=f"{years}y",
            interval="1d",
            group_by="ticker",
            auto_adjust=auto_adjust,
            actions=False,
            progress=False,
            threads=True,
            timeout=timeout,
        )
    except (yf.exceptions.YFException, YahooRequestException, requests.RequestException, TimeoutError, ValueError) as exc:
        raise RuntimeError(
            f"Yahoo Finance could not load daily history for the requested batch: {type(exc).__name__}."
        ) from None
    if data.empty:
        raise RuntimeError("Yahoo Finance returned no daily candles for the requested batch.")
    histories: dict[str, pd.DataFrame] = {}
    for symbol, ticker in tickers.items():
        try:
            histories[symbol] = _extract_yahoo_history(data, ticker)
        except (ValueError, RuntimeError):
            continue
    if not histories:
        raise RuntimeError("Yahoo Finance returned no valid daily candles for the requested batch.")
    return histories


def fetch_yahoo_history(symbol: str, *, years: int = 5, timeout: int = 20) -> pd.DataFrame:
    normalized_symbol = symbol.strip().upper()
    histories = fetch_yahoo_history_batch([normalized_symbol], years=years, timeout=timeout)
    if normalized_symbol not in histories:
        raise RuntimeError(f"Yahoo Finance did not return valid daily history for {yahoo_ticker(normalized_symbol)}.")
    return histories[normalized_symbol]


def fetch_nifty100_symbols(*, timeout: int = 20) -> list[str]:
    try:
        response = requests.get(
            YAHOO_UNIVERSE_URL,
            timeout=timeout,
            headers={"User-Agent": "Mozilla/5.0 (compatible; SwingEngine/1.0)"},
        )
        response.raise_for_status()
        members = pd.read_csv(pd.io.common.BytesIO(response.content))
    except (requests.RequestException, pd.errors.ParserError, ValueError) as exc:
        raise RuntimeError(f"Could not load the current Nifty 100 constituent list: {type(exc).__name__}.") from None
    if "Symbol" not in members.columns:
        raise RuntimeError("The published Nifty 100 list has an unexpected schema.")
    symbols = members["Symbol"].astype(str).str.strip().str.upper()
    symbols = [symbol for symbol in symbols if symbol and symbol != "NAN"]
    if len(symbols) < 90:
        raise RuntimeError(f"Only {len(symbols)} Nifty 100 symbols were returned; refusing a partial scan.")
    return symbols


def load_daily_histories(
    symbols: list[str] | tuple[str, ...],
    *,
    instrument_keys: dict[str, str] | None = None,
    years: int = 1,
    upstox: UpstoxService | None = None,
    timeout: int = 20,
) -> tuple[dict[str, HistoryResult], dict[str, str]]:
    """Batch Yahoo history, overlay recent Upstox candles, and report per-symbol failures."""
    if not 1 <= years <= 10:
        raise ValueError("Lookback must be between 1 and 10 years.")
    normalized_symbols = list(dict.fromkeys(symbol.strip().upper() for symbol in symbols if symbol.strip()))
    if not normalized_symbols:
        raise ValueError("At least one symbol is required for daily history.")

    upstox_histories: dict[str, pd.DataFrame] = {}
    upstox_issues: dict[str, str] = {}
    for symbol in normalized_symbols:
        instrument_key = (instrument_keys or {}).get(symbol)
        if upstox is None or not instrument_key:
            continue
        end = datetime.now(IST).date()
        start = end - timedelta(days=365)
        try:
            upstox_histories[symbol] = normalize_ohlcv(
                upstox.historical_candles(instrument_key, from_date=start, to_date=end)
            )
        except (UpstoxAPIError, ValueError) as exc:
            upstox_issues[symbol] = str(exc)

    yahoo_symbols = [
        symbol
        for symbol in normalized_symbols
        if years > 1 or symbol not in upstox_histories
    ]
    yahoo_histories: dict[str, pd.DataFrame] = {}
    yahoo_issue: str | None = None
    if yahoo_symbols:
        try:
            yahoo_histories = fetch_yahoo_history_batch(yahoo_symbols, years=years, timeout=timeout)
        except (RuntimeError, ValueError) as exc:
            yahoo_issue = str(exc)

    results: dict[str, HistoryResult] = {}
    failures: dict[str, str] = {}
    for symbol in normalized_symbols:
        upstox_history = upstox_histories.get(symbol)
        yahoo_history = yahoo_histories.get(symbol)
        if years == 1 and upstox_history is not None:
            results[symbol] = HistoryResult(upstox_history, "Upstox Historical Candle V3")
        elif yahoo_history is not None and upstox_history is not None:
            combined = pd.concat([yahoo_history, upstox_history])
            combined = combined[~combined.index.duplicated(keep="last")].sort_index()
            yahoo_volume = yahoo_history["volume"].reindex(combined.index)
            missing_volume = combined["volume"].isna() | (combined["volume"] <= 0)
            combined.loc[missing_volume, "volume"] = yahoo_volume.loc[missing_volume]
            results[symbol] = HistoryResult(
                normalize_ohlcv(combined),
                "Yahoo Finance + Upstox V3 (Upstox preferred for overlapping dates)",
            )
        elif yahoo_history is not None:
            reason = f" (Upstox unavailable: {upstox_issues[symbol]})" if symbol in upstox_issues else ""
            results[symbol] = HistoryResult(yahoo_history, f"Yahoo Finance{reason}")
        else:
            reasons = []
            if symbol in upstox_issues:
                reasons.append(f"Upstox: {upstox_issues[symbol]}")
            if yahoo_issue:
                reasons.append(f"Yahoo Finance: {yahoo_issue}")
            elif symbol not in yahoo_histories and yahoo_symbols:
                reasons.append(f"Yahoo Finance did not return valid history for {yahoo_ticker(symbol)}.")
            if years > 1 and upstox_history is not None:
                reasons.append("Upstox returned only one year, insufficient for the requested multi-year history.")
            failures[symbol] = "; ".join(reasons) or "No market-data source returned daily history."
    return results, failures


def load_daily_history(
    symbol: str,
    *,
    instrument_key: str | None = None,
    years: int = 1,
    upstox: UpstoxService | None = None,
    timeout: int = 20,
) -> HistoryResult:
    """Load one symbol using the shared batch loader."""
    normalized_symbol = symbol.strip().upper()
    results, failures = load_daily_histories(
        [normalized_symbol],
        instrument_keys={normalized_symbol: instrument_key} if instrument_key else None,
        years=years,
        upstox=upstox,
        timeout=timeout,
    )
    if normalized_symbol not in results:
        raise RuntimeError(failures[normalized_symbol])
    return results[normalized_symbol]


def resolve_instrument_keys(service: UpstoxService | None) -> dict[str, str]:
    if service is None:
        return {}
    from core.upstox_service import nifty100_instrument_map

    return nifty100_instrument_map()


def apply_live_quote(history: pd.DataFrame, quote: dict[str, Any], *, observed_at: datetime | None = None) -> pd.DataFrame:
    """Update today's daily OHLCV bar using a fresh Upstox full-market quote."""
    data = normalize_ohlcv(history)
    last_trade_time = quote.get("last_trade_time")
    if last_trade_time is None:
        raise ValueError("Upstox quote does not include last_trade_time.")
    try:
        timestamp = pd.to_datetime(int(last_trade_time), unit="ms", utc=True).tz_convert(IST)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Upstox quote has an invalid last_trade_time.") from exc
    observed = (observed_at or datetime.now(IST)).astimezone(IST)
    expected_date = observed.date()
    if timestamp.date() != expected_date:
        raise ValueError("Upstox quote is not from the current IST trading session.")
    if abs((observed - timestamp).total_seconds()) > 15 * 60:
        raise ValueError("Upstox quote is older than 15 minutes and is not suitable for live confirmation.")
    ohlc = quote.get("ohlc")
    if not isinstance(ohlc, dict):
        raise ValueError("Upstox quote does not include daily OHLC values.")
    try:
        open_price = float(ohlc["open"])
        high_price = float(ohlc["high"])
        low_price = float(ohlc["low"])
        close_price = float(quote["last_price"])
        volume = float(quote["volume"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Upstox quote is missing numeric daily OHLCV values.") from exc
    if min(open_price, high_price, low_price, close_price) <= 0 or volume < 0:
        raise ValueError("Upstox quote contains invalid daily OHLCV values.")
    if high_price < max(open_price, low_price, close_price) or low_price > min(open_price, high_price, close_price):
        raise ValueError("Upstox quote has inconsistent daily OHLC values.")

    daily_timestamp = pd.Timestamp(expected_date)
    data.loc[daily_timestamp, ["open", "high", "low", "close", "volume"]] = [
        open_price,
        high_price,
        low_price,
        close_price,
        volume,
    ]
    return data.sort_index()

"""Automatic OHLCV retrieval from Upstox with Yahoo Finance fallback."""

from dataclasses import dataclass
from datetime import date, datetime, timedelta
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


def fetch_yahoo_history(symbol: str, *, years: int = 5, timeout: int = 20) -> pd.DataFrame:
    if not 1 <= years <= 10:
        raise ValueError("Yahoo Finance lookback must be between 1 and 10 years.")
    ticker = yahoo_ticker(symbol)
    try:
        data = yf.Ticker(ticker).history(
            period=f"{years}y",
            interval="1d",
            auto_adjust=False,
            actions=False,
            timeout=timeout,
        )
    except (yf.exceptions.YFException, YahooRequestException, requests.RequestException, TimeoutError, ValueError) as exc:
        raise RuntimeError(f"Yahoo Finance could not load daily history for {ticker}: {type(exc).__name__}.") from None
    if data.empty:
        raise RuntimeError(f"Yahoo Finance returned no daily candles for {ticker}.")
    data.columns = [str(column).strip().lower().replace(" ", "_") for column in data.columns]
    required = {"open", "high", "low", "close", "volume"}
    if not required.issubset(data.columns):
        raise RuntimeError(f"Yahoo Finance history for {ticker} is missing OHLCV columns.")
    if isinstance(data.index, pd.DatetimeIndex) and data.index.tz is not None:
        data.index = data.index.tz_convert(IST).tz_localize(None)
    return normalize_ohlcv(data[["open", "high", "low", "close", "volume"]])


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


def load_daily_history(
    symbol: str,
    *,
    instrument_key: str | None = None,
    years: int = 1,
    upstox: UpstoxService | None = None,
    timeout: int = 20,
) -> HistoryResult:
    """Prefer recent official Upstox candles; fall back/extend with Yahoo daily history."""
    if not 1 <= years <= 10:
        raise ValueError("Lookback must be between 1 and 10 years.")

    upstox_history: pd.DataFrame | None = None
    upstox_issue: str | None = None
    if upstox is not None and instrument_key:
        end = datetime.now(IST).date()
        start = end - timedelta(days=365)
        try:
            upstox_history = normalize_ohlcv(
                upstox.historical_candles(instrument_key, from_date=start, to_date=end)
            )
        except (UpstoxAPIError, ValueError) as exc:
            upstox_issue = str(exc)

    if years == 1 and upstox_history is not None:
        return HistoryResult(upstox_history, "Upstox Historical Candle V3")

    try:
        yahoo_history = fetch_yahoo_history(symbol, years=years, timeout=timeout)
    except (RuntimeError, ValueError) as exc:
        if years == 1 and upstox_history is not None:
            return HistoryResult(upstox_history, "Upstox Historical Candle V3")
        reason = f"Upstox: {upstox_issue}; " if upstox_issue else ""
        raise RuntimeError(f"{reason}Yahoo Finance: {exc}") from None

    if upstox_history is None:
        reason = f" (Upstox unavailable: {upstox_issue})" if upstox_issue else ""
        return HistoryResult(yahoo_history, f"Yahoo Finance{reason}")

    combined = pd.concat([yahoo_history, upstox_history])
    combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    yahoo_volume = yahoo_history["volume"].reindex(combined.index)
    missing_volume = combined["volume"].isna() | (combined["volume"] <= 0)
    combined.loc[missing_volume, "volume"] = yahoo_volume.loc[missing_volume]
    return HistoryResult(normalize_ohlcv(combined), "Yahoo Finance + Upstox V3 (Upstox preferred for overlapping dates)")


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

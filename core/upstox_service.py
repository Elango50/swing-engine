"""Read-only Upstox market, portfolio, and GTT API client."""

from datetime import date, datetime, timedelta
import os
from typing import Any
from urllib.parse import quote
from zoneinfo import ZoneInfo

import pandas as pd
import requests


class UpstoxAPIError(RuntimeError):
    """Raised when an Upstox read request fails or returns an invalid response."""


class UpstoxService:
    def __init__(self, access_token: str | None = None, *, timeout: float = 20.0) -> None:
        self.access_token = (
            access_token
            or os.getenv("UPSTOX_ANALYTICS_TOKEN")
            or os.getenv("UPSTOX_ACCESS_TOKEN")
        )
        if not self.access_token:
            raise ValueError("Set the read-only UPSTOX_ACCESS_TOKEN environment secret.")
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {self.access_token}",
                "Accept": "application/json",
                "Api-Version": "2.0",
            }
        )

    def _get(self, path: str, *, params: dict[str, str] | None = None) -> dict[str, Any]:
        try:
            response = self.session.get(
                f"https://api.upstox.com{path}",
                params=params,
                timeout=self.timeout,
            )
            response.raise_for_status()
            payload = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise UpstoxAPIError(f"Upstox GET {path} failed: {exc}") from exc
        if payload.get("status") != "success":
            raise UpstoxAPIError(f"Upstox GET {path} returned an unsuccessful response: {payload}")
        return payload.get("data", {})

    def historical_candles(
        self,
        instrument_key: str,
        *,
        from_date: date | None = None,
        to_date: date | None = None,
    ) -> pd.DataFrame:
        end = to_date or datetime.now(ZoneInfo("Asia/Kolkata")).date()
        start = from_date or end - timedelta(days=550)
        key = quote(instrument_key, safe="")
        data = self._get(f"/v3/historical-candle/{key}/days/1/{end.isoformat()}/{start.isoformat()}")
        candles = data.get("candles", [])
        if not candles:
            raise UpstoxAPIError(f"No historical candles returned for {instrument_key}.")
        frame = pd.DataFrame(candles, columns=["timestamp", "open", "high", "low", "close", "volume", "open_interest"])
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
        frame = frame.set_index("timestamp").sort_index()
        return frame[["open", "high", "low", "close", "volume"]].astype(float)

    def quote(self, instrument_key: str) -> dict[str, Any]:
        data = self._get("/v2/market-quote/quotes", params={"instrument_key": instrument_key})
        if not data:
            raise UpstoxAPIError(f"No quote returned for {instrument_key}.")
        return data

    def quotes(self, instrument_keys: list[str]) -> dict[str, dict[str, Any]]:
        if not instrument_keys:
            return {}
        if len(instrument_keys) > 500:
            raise ValueError("Upstox supports at most 500 instruments per full-quote request.")
        data = self._get(
            "/v2/market-quote/quotes",
            params={"instrument_key": ",".join(instrument_keys)},
        )
        if not isinstance(data, dict):
            raise UpstoxAPIError("Upstox full-quote response did not contain an instrument mapping.")
        return data

    def holdings(self) -> list[dict[str, Any]]:
        data = self._get("/v2/portfolio/long-term-holdings")
        if not isinstance(data, list):
            raise UpstoxAPIError("Upstox holdings response was not a list.")
        return data

    def gtt_orders(self) -> list[dict[str, Any]]:
        data = self._get("/v3/order/gtt")
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            orders = data.get("orders", [])
            if isinstance(orders, list):
                return orders
        raise UpstoxAPIError("Upstox GTT response did not contain an order list.")


def nifty100_instrument_map(*, timeout: float = 20.0) -> dict[str, str]:
    """Resolve current Nifty 100 members to NSE cash instrument keys."""
    headers = {"User-Agent": "Mozilla/5.0 (compatible; SwingEngine/1.0)"}
    try:
        members_response = requests.get(
            "https://www.niftyindices.com/IndexConstituent/ind_nifty100list.csv",
            timeout=timeout,
            headers=headers,
        )
        members_response.raise_for_status()
        members = pd.read_csv(pd.io.common.BytesIO(members_response.content))
        symbols = members["Symbol"].astype(str).str.strip().str.upper()
        master_response = requests.get(
            "https://assets.upstox.com/market-quote/instruments/exchange/complete.csv.gz",
            timeout=timeout,
            headers=headers,
        )
        master_response.raise_for_status()
        master = pd.read_csv(pd.io.common.BytesIO(master_response.content), compression="gzip", low_memory=False)
    except (requests.RequestException, KeyError, ValueError, pd.errors.ParserError) as exc:
        raise UpstoxAPIError(f"Could not load Nifty 100 membership or Upstox instruments: {exc}") from exc

    symbol_column = next(
        (column for column in ("trading_symbol", "tradingsymbol") if column in master.columns),
        None,
    )
    required = {"instrument_key", "exchange", "instrument_type"}
    if symbol_column is None or not required.issubset(master.columns) or "Symbol" not in members.columns:
        raise UpstoxAPIError("Nifty 100 or Upstox instrument file has an unexpected schema.")
    equity = master[
        (master["exchange"] == "NSE_EQ")
        & (master["instrument_type"].astype(str).str.upper().isin({"EQUITY", "EQ"}))
    ].copy()
    equity[symbol_column] = equity[symbol_column].astype(str).str.strip().str.upper()
    equity = equity.drop_duplicates(symbol_column, keep="first").set_index(symbol_column)
    mapping = {
        symbol: str(equity.at[symbol, "instrument_key"])
        for symbol in symbols
        if symbol in equity.index
    }
    if len(mapping) < 90:
        raise UpstoxAPIError(
            f"Resolved only {len(mapping)} of {len(symbols)} Nifty 100 symbols to Upstox keys; refusing a partial universe scan."
        )
    return mapping

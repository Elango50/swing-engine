from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest
import requests
from unittest.mock import patch

from core.data_loader import (
    apply_live_quote,
    fetch_yahoo_history,
    fetch_yahoo_history_batch,
    load_daily_history,
    load_daily_histories,
    yahoo_ticker,
)
from core.upstox_service import UpstoxAPIError

IST = ZoneInfo("Asia/Kolkata")


def _bars(periods: int = 360) -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-01", periods=periods)
    close = pd.Series(np.linspace(100, 150, periods), index=dates)
    return pd.DataFrame(
        {
            "open": close * 0.999,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": 100_000,
        },
        index=dates,
    )


def test_yahoo_ticker_formats_nse_equities_and_nifty_index() -> None:
    assert yahoo_ticker("bel") == "BEL.NS"
    assert yahoo_ticker("^NSEI") == "^NSEI"


def test_upstox_recent_history_is_primary_without_extra_yahoo_call() -> None:
    expected = _bars()

    class FakeUpstox:
        def historical_candles(self, instrument_key: str, **kwargs: object) -> pd.DataFrame:
            assert instrument_key == "NSE_EQ|BEL"
            assert {"from_date", "to_date"}.issubset(kwargs)
            return expected

    with patch("core.data_loader.fetch_yahoo_history_batch") as yahoo:
        result = load_daily_history("BEL", instrument_key="NSE_EQ|BEL", upstox=FakeUpstox())

    assert result.source == "Upstox Historical Candle V3"
    pd.testing.assert_frame_equal(result.history, expected)
    yahoo.assert_not_called()


def test_yahoo_is_used_when_upstox_request_fails() -> None:
    expected = _bars()

    class FakeUpstox:
        def historical_candles(self, instrument_key: str, **kwargs: object) -> pd.DataFrame:
            raise UpstoxAPIError("request unavailable")

    with patch("core.data_loader.fetch_yahoo_history_batch", return_value={"BEL": expected}) as yahoo:
        result = load_daily_history("BEL", instrument_key="NSE_EQ|BEL", upstox=FakeUpstox())

    assert result.history.equals(expected)
    assert "Yahoo Finance" in result.source
    assert "Upstox unavailable" in result.source
    yahoo.assert_called_once_with(["BEL"], years=1, timeout=20)


def test_multiyear_history_merges_upstox_recent_candles_over_yahoo() -> None:
    yahoo_history = _bars(500)
    upstox_history = yahoo_history.tail(300).copy()
    upstox_history.iloc[-1, upstox_history.columns.get_loc("close")] += 1.0
    upstox_history.iloc[-1, upstox_history.columns.get_loc("high")] += 1.0

    class FakeUpstox:
        def historical_candles(self, instrument_key: str, **kwargs: object) -> pd.DataFrame:
            assert instrument_key == "NSE_EQ|BEL"
            assert {"from_date", "to_date"}.issubset(kwargs)
            return upstox_history

    with patch("core.data_loader.fetch_yahoo_history_batch", return_value={"BEL": yahoo_history}) as yahoo:
        result = load_daily_history("BEL", instrument_key="NSE_EQ|BEL", years=5, upstox=FakeUpstox())

    assert len(result.history) == len(yahoo_history)
    assert result.history.iloc[-1]["close"] == upstox_history.iloc[-1]["close"]
    assert "Upstox preferred" in result.source
    yahoo.assert_called_once_with(["BEL"], years=5, timeout=20)


def test_multiyear_merge_fills_missing_upstox_volume_from_yahoo() -> None:
    yahoo_history = _bars(500)
    upstox_history = yahoo_history.tail(300).copy()
    upstox_history["volume"] = 0

    class FakeUpstox:
        def historical_candles(self, instrument_key: str, **kwargs: object) -> pd.DataFrame:
            assert instrument_key == "NSE_EQ|BEL"
            assert {"from_date", "to_date"}.issubset(kwargs)
            return upstox_history

    with patch("core.data_loader.fetch_yahoo_history_batch", return_value={"BEL": yahoo_history}):
        result = load_daily_history("BEL", instrument_key="NSE_EQ|BEL", years=5, upstox=FakeUpstox())

    pd.testing.assert_series_equal(result.history["volume"], yahoo_history["volume"], check_freq=False)


def test_yahoo_history_uses_one_multi_ticker_download() -> None:
    history = _bars(30).rename(columns=str.title)
    tickers = ["BEL.NS", "^NSEI"]
    batch = pd.concat(
        {ticker: history for ticker in tickers},
        axis=1,
    )
    with patch("core.data_loader.yf.download", return_value=batch) as download:
        results = fetch_yahoo_history_batch(["BEL", "^NSEI"], years=5, auto_adjust=True)

    assert set(results) == {"BEL", "^NSEI"}
    assert len(results["BEL"]) == 30
    assert len(results["^NSEI"]) == 30
    download.assert_called_once()
    assert download.call_args.kwargs["tickers"] == tickers
    assert download.call_args.kwargs["group_by"] == "ticker"
    assert download.call_args.kwargs["auto_adjust"] is True


def test_daily_history_loader_batches_equity_and_benchmark_fallback() -> None:
    history = _bars(500)
    with patch(
        "core.data_loader.fetch_yahoo_history_batch",
        return_value={"BEL": history, "^NSEI": history},
    ) as batch:
        results, failures = load_daily_histories(["BEL", "^NSEI"], years=5)

    assert not failures
    assert set(results) == {"BEL", "^NSEI"}
    batch.assert_called_once_with(["BEL", "^NSEI"], years=5, timeout=20)


def test_yahoo_network_errors_are_reported_without_hiding_source() -> None:
    with patch(
        "core.data_loader.yf.download",
        side_effect=requests.ConnectionError("network unavailable"),
    ):
        with pytest.raises(RuntimeError, match="Yahoo Finance could not load daily history for the requested batch"):
            fetch_yahoo_history("BEL", years=5)


def test_live_upstox_quote_updates_today_daily_bar() -> None:
    now = datetime.now(IST).replace(second=0, microsecond=0)
    timestamp = int(now.timestamp() * 1000)
    history = _bars()
    history.loc[pd.Timestamp(now.date())] = [100, 105, 99, 102, 1000]
    quote = {
        "last_trade_time": str(timestamp),
        "last_price": 104,
        "volume": 20_000,
        "ohlc": {"open": 101, "high": 106, "low": 100, "close": 102},
    }

    updated = apply_live_quote(history, quote, observed_at=now)

    assert updated.loc[pd.Timestamp(now.date()), "close"] == 104
    assert updated.loc[pd.Timestamp(now.date()), "high"] == 106
    assert updated.loc[pd.Timestamp(now.date()), "volume"] == 20_000


def test_live_quote_from_a_different_session_is_rejected() -> None:
    now = datetime.now(IST)
    old_timestamp = int((now - timedelta(days=1)).timestamp() * 1000)
    quote = {
        "last_trade_time": str(old_timestamp),
        "last_price": 104,
        "volume": 20_000,
        "ohlc": {"open": 101, "high": 106, "low": 100, "close": 102},
    }
    with pytest.raises(ValueError, match="not from the current IST trading session"):
        apply_live_quote(_bars(), quote, observed_at=now)

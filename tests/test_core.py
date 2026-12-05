from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest
import requests
from unittest.mock import patch

from core.advisory import news_advisory, pullback_probability
from core.backtest import run_backtest
from core.costs import estimate_delivery_costs, position_metrics
from core.gates import distribution_days, evaluate_gates, evaluate_market_regime
from core.portfolio import available_slots
from core.scanner import scan_nifty100, send_telegram_alert
from core.upstox_service import UpstoxService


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


def test_default_position_sizing_and_fee_adjusted_risk() -> None:
    metrics = position_metrics(25_000, 415, 397.9, 471.8)
    assert metrics["quantity"] == 60
    assert metrics["allocated_cash"] == 24_900
    assert metrics["stop_loss_risk"] > 60 * (415 - 397.9)
    assert metrics["net_reward_to_risk"] > 0


def test_delivery_cost_includes_both_brokerage_legs_and_sell_dp_debit() -> None:
    costs = estimate_delivery_costs(100, 110, 10)
    assert costs.buy_brokerage == 20
    assert costs.sell_brokerage == 20
    assert costs.cdsl_dp_debit == 20
    assert costs.total > costs.buy_brokerage + costs.sell_brokerage


def test_distribution_days_only_count_down_sessions_on_higher_volume() -> None:
    bars = _bars(30)
    bars.iloc[-1, bars.columns.get_loc("close")] = bars["close"].iloc[-2] * 0.997
    bars.iloc[-1, bars.columns.get_loc("volume")] = 200_000
    assert distribution_days(bars) == 1


def test_market_regime_fails_closed_when_index_volume_is_unavailable() -> None:
    bars = _bars(360)
    bars["volume"] = 0
    result = evaluate_market_regime(bars)
    assert not result.passed
    assert any("volume is unavailable" in reason for reason in result.reasons)


def test_xgboost_advisory_probability_is_bounded() -> None:
    random = np.random.default_rng(42)
    periods = 500
    dates = pd.bdate_range("2024-01-01", periods=periods)
    close = 100 * np.exp(np.cumsum(random.normal(0.0003, 0.02, periods)))
    opening = close * (1 + random.normal(0, 0.005, periods))
    history = pd.DataFrame(
        {
            "open": opening,
            "high": np.maximum(opening, close) * (1 + random.uniform(0.005, 0.025, periods)),
            "low": np.minimum(opening, close) * (1 - random.uniform(0.005, 0.025, periods)),
            "close": close,
            "volume": random.integers(10_000, 100_000, periods),
        },
        index=dates,
    )
    probability, source = pullback_probability(history)
    assert 0 <= probability <= 100
    assert source == "XGBoost"


def test_news_advisory_flags_events_and_calculates_vader_polarity() -> None:
    response = requests.Response()
    response.status_code = 200
    response._content = (
        b"<rss><channel><item><title>Company reports strong earnings; FDA news pending</title></item>"
        b"</channel></rss>"
    )
    with patch("core.advisory.requests.get", return_value=response):
        polarity, headlines, flags, warning = news_advisory("BEL")
    assert polarity is not None
    assert headlines
    assert flags == ("earnings", "fda")
    assert warning is None


def test_gate_three_requires_confirmation_inside_ist_window() -> None:
    history = _bars()
    in_window = evaluate_gates(
        history,
        history,
        confirmed_at=datetime(2026, 12, 4, 15, 10, tzinfo=ZoneInfo("Asia/Kolkata")),
    )
    after_window = evaluate_gates(
        history,
        history,
        confirmed_at=datetime(2026, 12, 4, 15, 26, tzinfo=ZoneInfo("Asia/Kolkata")),
    )
    assert not any("outside" in reason for reason in in_window[2].reasons)
    assert any("outside" in reason for reason in after_window[2].reasons)


def test_stage_two_requires_a_full_52_week_history() -> None:
    short_history = _bars(220)
    gates = evaluate_gates(short_history, short_history)
    assert any("complete 52-week range" in reason for reason in gates[1].reasons)


def test_occupied_slots_skip_scanning_without_market_requests() -> None:
    state = {
        "slot_capital": 25_000,
        "slots": [{"slot": 1, "status": "active"}, {"slot": 2, "status": "active"}],
    }

    class NoRequestService:
        def historical_candles(self, instrument_key: str) -> pd.DataFrame:
            raise AssertionError(f"Unexpected data request for {instrument_key}")

    assert available_slots(state) == 0
    assert scan_nifty100(state, NoRequestService()) == ([], [])


def test_telegram_errors_never_expose_bot_token() -> None:
    secret_token = "bot-secret-value"
    candidate = {"symbol": "BEL", "entry_price": 100, "stop_price": 96, "target_price": 110}
    with patch(
        "core.scanner.requests.post",
        side_effect=requests.Timeout(f"https://api.telegram.org/{secret_token}/sendMessage"),
    ):
        with pytest.raises(RuntimeError) as error:
            send_telegram_alert(candidate, token=secret_token, chat_id="chat")
    assert secret_token not in str(error.value)


def test_empty_signal_backtest_preserves_initial_capital() -> None:
    history = _bars()
    result = run_backtest(history, history, slot_capital=25_000, slots=2)
    assert result.closed_trades == 0
    assert result.net_pnl == 0
    assert result.equity_curve.iloc[0] == 50_000
    assert result.max_drawdown == 0


def test_backtest_enters_next_session_and_applies_target_costs() -> None:
    history = _bars()
    signal = pd.Series(False, index=history.index)
    signal.iloc[300] = True
    atr = pd.Series(1.0, index=history.index)
    history.iloc[302, history.columns.get_loc("high")] = 250
    with patch("core.backtest._signals", return_value=(signal, atr)):
        result = run_backtest(history, history, slot_capital=25_000, slots=2, slippage_bps=0)

    assert result.closed_trades == 1
    assert result.trades.iloc[0]["entry_date"] == history.index[301]
    assert result.trades.iloc[0]["exit_date"] == history.index[302]
    assert result.trades.iloc[0]["exit_reason"] == "target"
    assert result.trades.iloc[0]["fees"] > 0


def test_historical_reader_uses_multi_year_v3_daily_endpoint() -> None:
    service = UpstoxService("test-token")
    candles = [
        ["2026-01-02T00:00:00+05:30", 100, 103, 99, 102, 1200, 0],
        ["2026-01-01T00:00:00+05:30", 98, 101, 97, 100, 1100, 0],
    ]
    with patch.object(service, "_get", return_value={"candles": candles}) as get:
        history = service.historical_candles(
            "NSE_EQ|INE263A01024",
            from_date=pd.Timestamp("2025-01-01").date(),
            to_date=pd.Timestamp("2026-01-02").date(),
        )
    assert get.call_args.args[0] == (
        "/v3/historical-candle/NSE_EQ%7CINE263A01024/days/1/2026-01-02/2025-01-01"
    )
    assert history["close"].tolist() == [100.0, 102.0]

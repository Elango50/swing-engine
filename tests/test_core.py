from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest
import requests
from unittest.mock import Mock, patch

from core.advisory import news_advisory, pullback_probability
from core.backtest import BacktestResult, load_nifty100_backtest_data, run_backtest
from core.costs import estimate_delivery_costs, minimum_target_for_rr, position_metrics
from core.data_loader import HistoryResult
from core.gates import GateResult, distribution_days, evaluate_gates, evaluate_market_regime
from core.scanner import scan_nifty100, send_telegram_alert
from core.upstox_service import UpstoxAPIError, UpstoxService, nifty100_instrument_map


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
    metrics = position_metrics(5_000, 100, 96, 106.5)
    assert metrics["quantity"] == 50
    assert metrics["allocated_cash"] == 5_000
    assert metrics["stop_loss_risk"] > 50 * (100 - 96)
    assert metrics["net_reward_to_risk"] > 0


def test_order_ticket_target_clears_minimum_return_and_net_reward_risk() -> None:
    trade_capital = 5_000
    entry = 123.45
    stop = entry * 0.96
    target = max(entry * 1.085, minimum_target_for_rr(trade_capital, entry, stop))
    metrics = position_metrics(trade_capital, entry, stop, target)

    assert metrics["quantity"] == int(trade_capital // entry)
    assert target >= entry * 1.085
    assert metrics["net_reward_to_risk"] >= 2.5
    assert metrics["net_reward"] > 0


def test_delivery_cost_includes_both_brokerage_legs_and_sell_dp_debit() -> None:
    costs = estimate_delivery_costs(100, 110, 10)
    assert costs.buy_brokerage == 20
    assert costs.sell_brokerage == 20
    assert costs.cdsl_dp_debit == 18.59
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


def test_market_regime_returns_funnel_diagnostics() -> None:
    bars = _bars(80)
    result = evaluate_market_regime(bars)

    assert result.metrics["nifty50_close"] == bars["close"].iloc[-1]
    assert result.metrics["nifty50_sma50"] == pytest.approx(bars["close"].rolling(50).mean().iloc[-1])
    assert result.metrics["distribution_days_25"] == 0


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


def test_gate_four_enforces_tighter_stop_and_target_thresholds() -> None:
    history = _bars()
    gates = evaluate_gates(
        history,
        history,
        entry_price=100.0,
        stop_price=95.0,
        target_price=108.0,
        trade_capital=5_000,
    )

    assert any("2%–4.5%" in reason for reason in gates[3].reasons)
    assert any("at least 8.5%" in reason for reason in gates[3].reasons)


def test_live_scan_fails_closed_without_upstox_token_or_instrument_map() -> None:
    confirmation = datetime(2026, 12, 4, 15, 5, tzinfo=ZoneInfo("Asia/Kolkata"))
    with patch("core.scanner.fetch_nifty100_symbols") as fetch_symbols:
        with pytest.raises(UpstoxAPIError, match="require an Upstox token"):
            scan_nifty100(confirmed_at=confirmation, mode="live")
    fetch_symbols.assert_not_called()

    with (
        patch("core.scanner.fetch_nifty100_symbols", return_value=["BEL"]),
        patch(
            "core.scanner.resolve_instrument_keys",
            side_effect=UpstoxAPIError("instrument service unavailable"),
        ),
    ):
        with pytest.raises(UpstoxAPIError, match="instrument map"):
            scan_nifty100(
                UpstoxService("test-token"),
                confirmed_at=confirmation,
                mode="live",
            )


def test_eod_gate1_counts_completed_current_session_volume() -> None:
    history = _bars(80)
    today = datetime.now(ZoneInfo("Asia/Kolkata")).date()
    history.index = pd.bdate_range(end=today, periods=len(history))
    history.index = history.index[:-1].append(pd.DatetimeIndex([pd.Timestamp(today)]))
    for offset in (25, 20, 15, 10, 1):
        index = len(history) - offset
        history.iloc[index, history.columns.get_loc("close")] = history["close"].iloc[index - 1] * 0.995
        history.iloc[index, history.columns.get_loc("volume")] = 200_000

    before_close = evaluate_market_regime(history)
    after_close = evaluate_market_regime(history, include_current_session=True)

    assert not any("5 distribution days" in reason for reason in before_close.reasons)
    assert any("5 distribution days" in reason for reason in after_close.reasons)


def test_eod_scanner_is_stateless_and_returns_all_qualifying_candidates() -> None:
    today = datetime.now(ZoneInfo("Asia/Kolkata")).date()
    history = _bars(360)
    history.index = pd.bdate_range(end=today, periods=len(history))
    history.index = history.index[:-1].append(pd.DatetimeIndex([pd.Timestamp(today)]))
    index = HistoryResult(history, "Yahoo Finance")
    stock = HistoryResult(history, "Yahoo Finance")
    symbols = ["BEL", "TCS", "INFY", "HDFCBANK", "ICICIBANK"]
    histories = {"^NSEI": index, **{symbol: stock for symbol in symbols}}
    passed_gates = [GateResult(number, f"Gate {number}", True, ("passed",)) for number in range(1, 5)]
    failed_stage2 = [
        GateResult(1, "Gate 1", True, ("passed",)),
        GateResult(2, "Gate 2", False, ("failed",)),
        GateResult(3, "Gate 3", True, ("passed",)),
        GateResult(4, "Gate 4", True, ("passed",)),
    ]
    failed_pullback = [
        GateResult(1, "Gate 1", True, ("passed",)),
        GateResult(2, "Gate 2", True, ("passed",)),
        GateResult(3, "Gate 3", False, ("failed",)),
        GateResult(4, "Gate 4", True, ("passed",)),
    ]
    failed_risk = [
        GateResult(1, "Gate 1", True, ("passed",)),
        GateResult(2, "Gate 2", True, ("passed",)),
        GateResult(3, "Gate 3", True, ("passed",)),
        GateResult(4, "Gate 4", False, ("failed",)),
    ]
    regime = GateResult(
        1,
        "Regime",
        True,
        ("passed",),
        metrics={
            "nifty50_close": 26_000.0,
            "nifty50_sma50": 25_500.0,
            "distribution_days_25": 2,
        },
    )
    evaluation_results = [passed_gates, passed_gates, failed_stage2, failed_pullback, failed_risk]
    confirmation = datetime.combine(today, datetime.min.time(), tzinfo=ZoneInfo("Asia/Kolkata")).replace(hour=16)
    with (
        patch("core.scanner.fetch_nifty100_symbols", return_value=symbols),
        patch("core.scanner.resolve_instrument_keys", return_value={}),
        patch("core.scanner.load_daily_histories", return_value=(histories, {})),
        patch("core.scanner.evaluate_market_regime", return_value=regime),
        patch("core.scanner.evaluate_gates", side_effect=evaluation_results) as evaluate,
        patch("core.scanner.atr_series", return_value=pd.Series([2.0], index=[history.index[-1]])),
    ):
        candidates, failures, funnel = scan_nifty100(
            trade_capital=5_000,
            confirmed_at=confirmation,
            mode="eod",
        )

    assert not failures
    assert [candidate["symbol"] for candidate in candidates] == ["BEL", "TCS"]
    assert all(candidate["trade_capital"] == 5_000 for candidate in candidates)
    assert all(candidate["quantity"] == 33 for candidate in candidates)
    assert all(candidate["trailing_gap"] == 4.0 for candidate in candidates)
    assert evaluate.call_args.kwargs["require_confirmation_window"] is False
    assert evaluate.call_args.kwargs["include_current_session"] is True
    assert funnel.loaded == 5
    assert funnel.gate1_regime == "PASS"
    assert funnel.gate2_stage2 == 4
    assert funnel.gate3_pullback == 3
    assert funnel.gate4_rr_fees == 2
    assert funnel.nifty50_close == 26_000.0
    assert funnel.nifty50_sma50 == 25_500.0
    assert funnel.distribution_days_25 == 2


def test_scanner_reports_gate1_failure_and_zero_downstream_counts() -> None:
    today = datetime.now(ZoneInfo("Asia/Kolkata")).date()
    history = _bars(360)
    history.index = pd.bdate_range(end=today, periods=len(history))
    history.index = history.index[:-1].append(pd.DatetimeIndex([pd.Timestamp(today)]))
    stock = HistoryResult(history, "Yahoo Finance")
    regime = GateResult(
        1,
        "Regime",
        False,
        ("Nifty 50 is not above its 50-DMA.",),
        metrics={
            "nifty50_close": 24_000.0,
            "nifty50_sma50": 24_500.0,
            "distribution_days_25": 1,
        },
    )
    confirmation = datetime.combine(today, datetime.min.time(), tzinfo=ZoneInfo("Asia/Kolkata")).replace(hour=16)

    with (
        patch("core.scanner.fetch_nifty100_symbols", return_value=["BEL"]),
        patch("core.scanner.resolve_instrument_keys", return_value={}),
        patch(
            "core.scanner.load_daily_histories",
            return_value=({"^NSEI": stock, "BEL": stock}, {}),
        ),
        patch("core.scanner.evaluate_market_regime", return_value=regime),
        patch("core.scanner.evaluate_gates") as evaluate,
    ):
        candidates, failures, funnel = scan_nifty100(confirmed_at=confirmation, mode="eod")

    assert candidates == []
    assert any("Global Gate 1 closed" in failure for failure in failures)
    assert funnel.loaded == 1
    assert funnel.gate1_regime == "FAIL"
    assert funnel.gate2_stage2 == funnel.gate3_pullback == funnel.gate4_rr_fees == 0
    assert funnel.nifty50_close == 24_000.0
    assert funnel.nifty50_sma50 == 24_500.0
    assert funnel.distribution_days_25 == 1
    evaluate.assert_not_called()


def test_telegram_errors_never_expose_bot_token() -> None:
    secret_token = "bot-secret-value"
    candidate = {
        "symbol": "BEL",
        "trade_capital": 5_000,
        "quantity": 50,
        "entry_price": 100,
        "stop_price": 96,
        "trailing_gap": 3,
        "target_price": 110,
        "estimated_costs": 60,
        "net_profit_at_target": 400,
        "net_reward_to_risk": 2.7,
    }
    with patch(
        "core.scanner.requests.post",
        side_effect=requests.Timeout(f"https://api.telegram.org/{secret_token}/sendMessage"),
    ):
        with pytest.raises(RuntimeError) as error:
            send_telegram_alert(candidate, token=secret_token, chat_id="chat")
    assert secret_token not in str(error.value)


def test_telegram_requires_credentials_when_a_review_ticket_is_sent() -> None:
    with pytest.raises(ValueError, match="TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are required"):
        send_telegram_alert({}, token="", chat_id="")


def test_telegram_review_ticket_contains_order_calculations_without_placing_an_order() -> None:
    candidate = {
        "symbol": "BEL",
        "trade_capital": 5_000,
        "quantity": 50,
        "entry_price": 100,
        "stop_price": 96,
        "trailing_gap": 3,
        "target_price": 110,
        "estimated_costs": 58.59,
        "net_profit_at_target": 400,
        "net_reward_to_risk": 2.7,
    }
    with patch("core.scanner.requests.post") as post:
        post.return_value.json.return_value = {"ok": True}
        send_telegram_alert(candidate, token="test-token", chat_id="test-chat")

    alert_text = post.call_args.kwargs["json"]["text"]
    assert "Qty 50" in alert_text
    assert "2.0× ATR trailing gap" in alert_text
    assert "activates at +6%" in alert_text
    assert "Net profit at target" in alert_text
    assert "no order was placed" in alert_text


def test_empty_signal_backtest_preserves_initial_capital() -> None:
    history = _bars()
    result = run_backtest(history, history, trade_capital=5_000)
    assert result.closed_trades == 0
    assert result.net_pnl == 0
    assert result.equity_curve.iloc[0] == 10_000
    assert result.max_drawdown == 0


def test_backtest_drawdown_includes_loss_on_first_measured_trade_day() -> None:
    history = _bars()
    history.iloc[301, history.columns.get_indexer(["open", "high", "low", "close"])] = [90, 95, 80, 90]
    signal = pd.Series(False, index=history.index)
    signal.iloc[300] = True
    atr = pd.Series(1.0, index=history.index)

    with patch("core.backtest._signals", return_value=(signal, atr)):
        result = run_backtest(
            history,
            history,
            trade_capital=5_000,
            max_open_trades=1,
            slippage_bps=0,
        )

    assert result.equity_curve.iloc[0] == 10_000
    assert result.capital_base == 10_000
    assert result.max_drawdown == pytest.approx(
        (result.equity_curve.min() - 10_000) / 10_000
    )
    assert result.max_drawdown < 0


def test_backtest_enters_at_signal_close_with_slippage_and_ignores_signal_bar_extremes() -> None:
    history = _bars()
    signal = pd.Series(False, index=history.index)
    signal.iloc[300] = True
    atr = pd.Series(1.0, index=history.index)
    history.iloc[300, history.columns.get_loc("open")] = 50
    history.iloc[300, history.columns.get_loc("high")] = 120
    history.iloc[300, history.columns.get_loc("low")] = 80
    history.iloc[302, history.columns.get_loc("high")] = 250
    with patch("core.backtest._signals", return_value=(signal, atr)):
        result = run_backtest(history, history, trade_capital=5_000)

    assert result.closed_trades == 1
    assert result.trades.iloc[0]["entry_date"] == history.index[300]
    assert result.trades.iloc[0]["entry_price"] == pytest.approx(
        history["close"].iloc[300] * 1.001
    )
    assert result.trades.iloc[0]["exit_date"] == history.index[302]
    assert result.trades.iloc[0]["exit_reason"] == "target"
    assert result.trades.iloc[0]["fees"] > 0


def test_portfolio_backtest_caps_open_positions_and_deducts_round_trip_costs() -> None:
    dates = pd.bdate_range("2024-01-01", periods=20)
    history = pd.DataFrame(
        {
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
            "volume": 100_000,
        },
        index=dates,
    )
    signal = pd.Series(False, index=dates)
    signal.iloc[0] = True
    atr = pd.Series(2.0, index=dates)

    with patch("core.backtest._signals", return_value=(signal, atr)):
        result = run_backtest(
            {"AAA": history, "BBB": history, "CCC": history},
            history,
            trade_capital=5_000,
            max_open_trades=2,
        )

    assert set(result.trades["symbol"]) == {"AAA", "BBB"}
    assert result.trades["quantity"].tolist() == [49, 49]
    for trade in result.trades.itertuples():
        entry_price = float(trade.entry_price)
        exit_price = float(trade.exit_price)
        quantity = int(trade.quantity)
        assert entry_price == pytest.approx(100.0 * 1.001)
        assert exit_price == pytest.approx(100.0 * 0.999)
        expected_costs = estimate_delivery_costs(entry_price, exit_price, quantity)
        assert trade.fees == expected_costs.total
        assert float(trade.net_pnl) == pytest.approx(
            quantity * (exit_price - entry_price) - expected_costs.total
        )
        assert trade.exit_reason == "end of data"


def test_backtest_trailing_stop_activates_after_close_and_exits_next_session() -> None:
    dates = pd.bdate_range("2024-01-01", periods=35)
    history = pd.DataFrame(
        {
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
            "volume": 100_000,
        },
        index=dates,
    )
    history.loc[dates[1], ["high", "close"]] = [106.0, 106.0]
    history.loc[dates[2], ["open", "high", "low", "close"]] = [105.0, 106.0, 102.0, 104.0]
    signal = pd.Series(False, index=dates)
    signal.iloc[0] = True
    atr = pd.Series(2.0, index=dates)

    with patch("core.backtest._signals", return_value=(signal, atr)):
        result = run_backtest(history, history, trade_capital=5_000, slippage_bps=0)

    trade = result.trades.iloc[0]
    assert trade["exit_date"] == dates[2]
    assert trade["exit_reason"] == "trailing stop"
    assert trade["exit_price"] == pytest.approx(102.0)


def test_backtest_does_not_activate_trailing_stop_before_six_percent_gain() -> None:
    dates = pd.bdate_range("2024-01-01", periods=25)
    history = pd.DataFrame(
        {
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
            "volume": 100_000,
        },
        index=dates,
    )
    history.loc[dates[1], ["high", "close"]] = [105.99, 105.99]
    history.loc[dates[2], ["open", "high", "low", "close"]] = [100.0, 101.0, 95.0, 100.0]
    signal = pd.Series(False, index=dates)
    signal.iloc[0] = True
    atr = pd.Series(2.0, index=dates)

    with patch("core.backtest._signals", return_value=(signal, atr)):
        result = run_backtest(history, history, trade_capital=5_000, slippage_bps=0)

    trade = result.trades.iloc[0]
    assert trade["exit_reason"] == "stop loss"
    assert trade["exit_price"] == pytest.approx(96.0)


def test_backtest_enforces_45_session_maximum_hold() -> None:
    history = _bars(55)
    history.loc[:, ["open", "high", "low", "close"]] = [100.0, 101.0, 99.0, 100.0]
    signal = pd.Series(False, index=history.index)
    signal.iloc[0] = True
    atr = pd.Series(1.0, index=history.index)

    with patch("core.backtest._signals", return_value=(signal, atr)):
        result = run_backtest(history, history, trade_capital=5_000, slippage_bps=0)

    trade = result.trades.iloc[0]
    assert trade["exit_reason"] == "max holding period"
    assert trade["bars_held"] == 45
    assert trade["exit_date"] == history.index[45]


def test_backtest_trade_diagnostics_include_returns_holding_time_and_fees() -> None:
    trades = pd.DataFrame(
        [
            {"entry_price": 100.0, "quantity": 10, "net_pnl": 200.0, "bars_held": 5, "fees": 50.0},
            {"entry_price": 100.0, "quantity": 10, "net_pnl": -100.0, "bars_held": 15, "fees": 60.0},
        ]
    )
    result = BacktestResult(
        trades=trades,
        equity_curve=pd.Series(dtype=float),
        win_rate=0.5,
        profit_factor=2.0,
        max_drawdown=-0.01,
        net_pnl=100.0,
        closed_trades=2,
    )

    assert result.trade_diagnostics() == {
        "average_winner_pct": 20.0,
        "average_loser_pct": -10.0,
        "average_holding_days": 10.0,
        "total_fees": 110.0,
    }


def test_backtest_data_uses_adjusted_batch_and_reuses_24_hour_parquet_cache(tmp_path: Path) -> None:
    history = _bars(300)
    cache_path = tmp_path / "data" / "backtest_cache.parquet"
    returned = {"BEL": history, "SUNPHARMA": history, "^NSEI": history}
    with (
        patch("core.backtest.fetch_nifty100_symbols", return_value=["BEL", "SUNPHARMA"]),
        patch("core.backtest.fetch_yahoo_history_batch", return_value=returned) as batch,
    ):
        fetched = load_nifty100_backtest_data(cache_path)
        assert not fetched.cache_hit
        assert set(fetched.stock_histories) == {"BEL", "SUNPHARMA"}
        assert cache_path.exists()
        batch.assert_called_once_with(
            ["BEL", "SUNPHARMA", "^NSEI"],
            years=5,
            auto_adjust=True,
        )

        cache_time = datetime.fromtimestamp(cache_path.stat().st_mtime, timezone.utc)
        reused = load_nifty100_backtest_data(cache_path, now=cache_time + timedelta(hours=23))
        assert reused.cache_hit
        assert set(reused.stock_histories) == {"BEL", "SUNPHARMA"}
        batch.assert_called_once()

        expired = load_nifty100_backtest_data(cache_path, now=cache_time + timedelta(hours=25))
        assert not expired.cache_hit
        assert batch.call_count == 2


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


def test_instrument_map_accepts_current_upstox_tradingsymbol_column() -> None:
    symbols = [f"SYMBOL{index}" for index in range(90)]
    members = pd.DataFrame({"Symbol": symbols})
    master = pd.DataFrame(
        {
            "instrument_key": [f"NSE_EQ|{symbol}" for symbol in symbols],
            "tradingsymbol": symbols,
            "exchange": ["NSE_EQ"] * len(symbols),
            "instrument_type": ["EQ"] * len(symbols),
        }
    )
    response = Mock(content=b"")

    with (
        patch("core.upstox_service.requests.get", return_value=response),
        patch("core.upstox_service.pd.read_csv", side_effect=[members, master]),
    ):
        mapping = nifty100_instrument_map()

    assert mapping == {symbol: f"NSE_EQ|{symbol}" for symbol in symbols}

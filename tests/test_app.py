import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from core.backtest import BacktestData, BacktestResult
from core.data_loader import HistoryResult
from core.gates import ScanFunnel


def test_dashboard_loads_token_from_local_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    project_dir = Path(__file__).resolve().parents[1]
    env_file = project_dir / ".env"
    if env_file.exists():
        pytest.skip("Preserving the existing local .env file")

    monkeypatch.delenv("UPSTOX_ACCESS_TOKEN", raising=False)
    env_file.write_text("UPSTOX_ACCESS_TOKEN=local-dotenv-test-token\n", encoding="utf-8")
    try:
        app = AppTest.from_file(project_dir / "app.py").run(timeout=60)
        assert not app.exception
        assert os.getenv("UPSTOX_ACCESS_TOKEN") == "local-dotenv-test-token"
    finally:
        env_file.unlink(missing_ok=True)


def test_dashboard_has_single_trade_capital_input_with_required_defaults() -> None:
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(app_path).run(timeout=60)
    assert not app.exception
    capital_input = app.number_input(key="trade_capital")
    assert capital_input.value == 25_000
    assert capital_input.min == 5_000
    assert capital_input.max == 100_000
    assert capital_input.step == 1_000
    assert sum(widget.label == "Trade Capital (₹)" for widget in app.number_input) == 1

    capital_input.set_value(10_000).run(timeout=60)

    assert not app.exception
    assert app.number_input(key="trade_capital").value == 10_000


def test_order_ticket_uses_trade_capital_and_shows_fee_adjusted_metrics() -> None:
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    dates = pd.bdate_range("2025-01-01", periods=60)
    close = pd.Series(np.linspace(80, 100, len(dates)), index=dates)
    history = pd.DataFrame(
        {
            "open": close - 0.25,
            "high": close + 2,
            "low": close - 2,
            "close": close,
            "volume": 100_000,
        },
        index=dates,
    )
    app = AppTest.from_file(app_path).run(timeout=60)
    app.number_input(key="trade_capital").set_value(5_000).run(timeout=60)
    app.number_input(key="ticket_entry_override").set_value(100).run(timeout=60)
    with patch(
        "core.data_loader.load_daily_history",
        return_value=HistoryResult(history, "test data"),
    ):
        app.button[0].click().run(timeout=60)

    assert not app.exception
    metric_values = {metric.label: metric.value for metric in app.metric}
    assert metric_values["Quantity"] == "50"
    assert metric_values["Initial stop-loss"] == "₹96.00"
    assert metric_values["2.0× ATR(14) trail gap"] == "₹8.00"
    assert metric_values["Round-trip fees"].startswith("₹")
    assert metric_values["Net reward-to-risk"].endswith(":1")


def test_backtester_shows_portfolio_metrics_and_split_periods() -> None:
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    dates = pd.to_datetime(["2022-01-03", "2024-12-31", "2025-01-03"])
    history = pd.DataFrame(
        {
            "open": [100.0, 100.0, 100.0],
            "high": [101.0, 101.0, 101.0],
            "low": [99.0, 99.0, 99.0],
            "close": [100.0, 100.0, 100.0],
            "volume": [100_000, 100_000, 100_000],
        },
        index=dates,
    )
    backtest_data = BacktestData(
        {"BEL": history},
        history,
        ("BEL", "^NSEI"),
        (),
        False,
    )
    trades = pd.DataFrame(
        [
            {
                "symbol": "BEL",
                "entry_date": pd.Timestamp("2022-01-02"),
                "exit_date": pd.Timestamp("2022-01-03"),
                "entry_price": 100.0,
                "exit_price": 110.0,
                "quantity": 10,
                "exit_reason": "target",
                "bars_held": 2,
                "fees": 50.0,
                "net_pnl": 300.0,
            },
            {
                "symbol": "BEL",
                "entry_date": pd.Timestamp("2025-01-02"),
                "exit_date": pd.Timestamp("2025-01-03"),
                "entry_price": 100.0,
                "exit_price": 90.0,
                "quantity": 10,
                "exit_reason": "stop loss",
                "bars_held": 2,
                "fees": 50.0,
                "net_pnl": -100.0,
            },
        ]
    )
    result = BacktestResult(
        trades,
        pd.Series([50_000.0, 50_300.0, 50_200.0], index=dates, name="equity"),
        win_rate=0.5,
        profit_factor=3.0,
        max_drawdown=-0.02,
        net_pnl=200.0,
        closed_trades=2,
    )

    class FakeTab:
        def __init__(self, opened: bool) -> None:
            self.open = opened

        def __enter__(self) -> "FakeTab":
            return self

        def __exit__(self, *_: object) -> bool:
            return False

    with (
        patch(
            "streamlit.tabs",
            return_value=[FakeTab(False), FakeTab(False), FakeTab(True), FakeTab(False)],
        ),
        patch(
            "streamlit.button",
            side_effect=lambda label, **_: label == "Fetch five-year data & run portfolio backtest",
        ),
        patch("core.backtest.load_nifty100_backtest_data", return_value=backtest_data),
        patch("core.backtest.run_backtest", return_value=result) as run,
    ):
        app = AppTest.from_file(app_path).run(timeout=60)

    assert not app.exception
    assert {metric.label for metric in app.metric} >= {
        "Total Trades",
        "Win Rate (%)",
        "Profit Factor",
        "Net P&L After All Fees (₹)",
        "Max Drawdown (%)",
    }
    assert len(app.dataframe) == 3
    diagnostics = next(
        frame.value
        for frame in app.dataframe
        if "Average winner (%)" in frame.value.columns
    )
    assert diagnostics.loc[0, "Average winner (%)"] == "+30.00%"
    assert diagnostics.loc[0, "Average loser (%)"] == "-10.00%"
    assert diagnostics.loc[0, "Average holding days"] == "2.0"
    assert diagnostics.loc[0, "Total Upstox fees paid (₹)"] == "₹100.00"
    assert run.call_args.kwargs["trade_capital"] == 25_000
    assert run.call_args.kwargs["max_open_trades"] == 2
    assert run.call_args.kwargs["slippage_bps"] == 10


def test_scanner_displays_funnel_when_no_candidates_pass() -> None:
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    dates = pd.bdate_range("2025-01-01", periods=60)
    close = pd.Series(np.linspace(80, 100, len(dates)), index=dates)
    history = pd.DataFrame(
        {
            "open": close - 0.25,
            "high": close + 2,
            "low": close - 2,
            "close": close,
            "volume": 100_000,
        },
        index=dates,
    )
    funnel = ScanFunnel(100, "FAIL", 25_000.0, 24_500.0, 4)

    class FakeTab:
        def __init__(self, opened: bool) -> None:
            self.open = opened

        def __enter__(self) -> "FakeTab":
            return self

        def __exit__(self, *_: object) -> bool:
            return False

    with (
        patch(
            "streamlit.tabs",
            return_value=[FakeTab(False), FakeTab(True), FakeTab(False), FakeTab(False)],
        ),
        patch(
            "streamlit.button",
            side_effect=lambda label, *args, **kwargs: label == "Run four-gate scan",
        ),
        patch("core.scanner.scan_nifty100", return_value=([], [], funnel)),
        patch(
            "core.data_loader.load_daily_history",
            return_value=HistoryResult(history, "test data"),
        ),
    ):
        app = AppTest.from_file(app_path).run(timeout=60)

    assert not app.exception
    metric_values = {metric.label: metric.value for metric in app.metric}
    assert metric_values["Loaded"] == "100"
    assert metric_values["Gate 1 · Regime"] == "FAIL"
    assert metric_values["Gate 2 · Stage 2"] == "0"
    assert metric_values["Gate 3 · Pullback"] == "0"
    assert metric_values["Gate 4 · RR / fees"] == "0"
    assert any("distribution days (25 sessions): 4" in caption.value for caption in app.caption)

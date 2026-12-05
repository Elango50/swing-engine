import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from core.data_loader import HistoryResult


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
    assert capital_input.value == 5_000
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
    assert metric_values["1.5× ATR(14) trail gap"] == "₹6.00"
    assert metric_values["Round-trip fees"].startswith("₹")
    assert metric_values["Net reward-to-risk"].endswith(":1")

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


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


def test_dashboard_renders_and_slot_capital_recalculates() -> None:
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(app_path).run(timeout=60)
    assert not app.exception
    capital_metric = next(metric for metric in app.metric if metric.label == "Total capital")
    assert capital_metric.value == "₹50,000.00"

    app.selectbox(key="slot_capital_choice").select("₹30,000").run(timeout=60)

    assert not app.exception
    capital_metric = next(metric for metric in app.metric if metric.label == "Total capital")
    assert capital_metric.value == "₹60,000.00"
    assert any("72 shares" in caption.value for caption in app.caption)

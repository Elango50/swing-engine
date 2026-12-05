from pathlib import Path

from streamlit.testing.v1 import AppTest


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

"""Streamlit dashboard for the read-only, four-gate Nifty 100 strategy."""

from datetime import datetime
from datetime import time as clock_time
import os
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

from core.advisory import build_advisory
from core.backtest import run_backtest
from core.costs import estimate_delivery_costs, position_metrics
from core.market_data import HistoryResult, load_daily_history, resolve_instrument_keys
from core.portfolio import available_slots, load_slots_state, occupied_slots
from core.scanner import scan_nifty100, send_telegram_alert
from core.upstox_service import UpstoxAPIError, UpstoxService

IST = ZoneInfo("Asia/Kolkata")
STATE_PATH = Path(__file__).resolve().parent / "slots_state.json"
st.set_page_config(
    page_title="Swing Engine | Nifty 100",
    page_icon=":material/query_stats:",
    layout="wide",
)


def _secret(name: str) -> str:
    try:
        value = st.secrets.get(name)
    except FileNotFoundError:
        value = None
    return str(value or os.getenv(name, ""))


def _upstox_token() -> str:
    return _secret("UPSTOX_ANALYTICS_TOKEN") or _secret("UPSTOX_ACCESS_TOKEN")


@st.cache_data(ttl=900, max_entries=128)
def _load_history(
    symbol: str,
    instrument_key: str | None,
    years: int,
    token: str,
) -> HistoryResult:
    service = UpstoxService(token) if token else None
    return load_daily_history(symbol, instrument_key=instrument_key, years=years, upstox=service)


@st.cache_data(ttl=86400, max_entries=2)
def _load_instrument_map(token: str) -> dict[str, str]:
    if not token:
        return {}
    return resolve_instrument_keys(UpstoxService(token))


def _currency(value: float) -> str:
    return f"₹{value:,.2f}"


def _render_portfolio(state: dict[str, object], slot_capital: float) -> None:
    st.subheader("Delivery slots")
    cards = st.columns(2)
    for card, slot in zip(cards, state["slots"]):
        with card.container(border=True, height="stretch"):
            if slot.get("status") == "active":
                st.markdown(f"**Slot {slot['slot']} · {slot['symbol']}**")
                st.caption("Active cash-equity delivery position")
                actual_quantity = int(slot["quantity"])
                entry = float(slot["entry_price"])
                stop = float(slot["trailing_stop"])
                target = float(slot["target"])
                sizing = position_metrics(slot_capital, entry, stop, target)
                st.metric("Held shares", f"{actual_quantity}")
                st.metric("Held cost", _currency(entry * actual_quantity))
                st.caption(f"Entry {_currency(entry)} · trailing stop {_currency(stop)} · target {_currency(target)}")
                st.caption(f"Active OCO GTT: `{slot['active_oco_gtt']}`")
                st.caption(
                    f"At selected slot capital: {sizing['quantity']} shares, "
                    f"allocated {_currency(float(sizing['allocated_cash']))}; "
                    f"estimated round-trip costs {_currency(float(sizing['target_costs']))}."
                )
                st.caption(
                    f"Stop-loss risk {_currency(float(sizing['stop_loss_risk']))} · "
                    f"net reward {_currency(float(sizing['net_reward']))} · "
                    f"net R:R {float(sizing['net_reward_to_risk']):.2f}:1."
                )
                fee_details = estimate_delivery_costs(entry, target, int(sizing["quantity"]))
                with st.expander(f"Estimated delivery charge breakdown · {_currency(fee_details.total)}"):
                    st.table(
                        {
                            "Buy brokerage": _currency(fee_details.buy_brokerage),
                            "Sell brokerage": _currency(fee_details.sell_brokerage),
                            "STT (buy + sell)": _currency(fee_details.stt),
                            "Stamp duty (buy)": _currency(fee_details.stamp_duty),
                            "NSE transaction charges": _currency(fee_details.exchange_charges),
                            "SEBI turnover charges": _currency(fee_details.sebi_charges),
                            "GST": _currency(fee_details.gst),
                            "CDSL DP debit (sell)": _currency(fee_details.cdsl_dp_debit),
                        },
                        border="horizontal",
                        width="content",
                        alt="Estimated buy, sell, tax, exchange, GST, and CDSL charges at the selected slot capital",
                    )
            else:
                watch = slot.get("watchlist", {})
                st.markdown(f"**Slot {slot['slot']} · cash**")
                st.metric("Available capital", _currency(slot_capital))
                st.caption(
                    f"Watchlist: {watch.get('symbol', '—')} · structural floor "
                    f"{_currency(float(watch.get('structural_floor', 0)))} · "
                    f"reclaim trigger > {_currency(float(watch.get('reclaim_trigger', 0)))}."
                )
                st.caption("No position is held in this slot.")


state = load_slots_state(STATE_PATH)
st.title("Nifty 100 swing engine", icon=":material/query_stats:")
st.caption(
    "Deterministic four-gate · delivery-only cash equities · Upstox read-only · "
    "No F&O, intraday, or order placement."
)

with st.sidebar:
    st.subheader("Capital & sizing")
    options = [
        "₹25,000 · default",
        "₹10,000",
        "₹15,000",
        "₹30,000",
        "₹50,000",
        "Custom…",
    ]
    choice = st.selectbox("Slot capital", options, index=0, key="slot_capital_choice")
    if choice == "Custom…":
        slot_capital = float(
            st.number_input(
                "Custom slot capital (₹)",
                min_value=1_000,
                max_value=1_000_000,
                value=int(state["slot_capital"]),
                step=1_000,
                key="custom_slot_capital",
            )
        )
    else:
        slot_capital = float(choice.split("₹")[1].split(" ")[0].replace(",", ""))
    total_capital = slot_capital * len(state["slots"])
    st.metric("Total capital", _currency(total_capital))
    st.caption("Sizing uses floor(slot capital ÷ entry price); existing held quantities are not changed.")

free_slots = available_slots(state)
with st.container(horizontal=True):
    st.metric("Slots in use", f"{len(occupied_slots(state))} / {len(state['slots'])}")
    st.metric("Available slots", f"{free_slots}")
    st.metric("Session", datetime.now(IST).strftime("%d %b %Y · %I:%M %p IST"))

overview_tab, scanner_tab, backtest_tab, upstox_tab = st.tabs(
    ["Portfolio", "Scanner & advisory", "Backtester", "Upstox reader"],
    on_change="rerun",
)

if overview_tab.open:
    with overview_tab:
        _render_portfolio(state, slot_capital)
        if free_slots == 0:
            st.info("All slots are occupied; 0 daily checks needed. New entry alerts are suppressed.")
        st.subheader("4-gate checklist")
        st.dataframe(
            pd.DataFrame(
                [
                    ("1", "Nifty 50 regime", "> 50-DMA; fewer than 5 distribution days in 25 sessions"),
                    ("2", "Stage 2 trend", "Close > SMA(50) > SMA(150) > SMA(200), rising SMA(200), relative strength"),
                    ("3", "Pullback / VCP", "Green close in upper range, quiet volume, higher swing low, within 6% of 50-DMA"),
                    ("4", "Risk / costs", "2–7% stop, 1.5× ATR trail, ≥6.5% target, net R:R ≥2.5:1"),
                ],
                columns=["Gate", "Rule", "Hard requirements"],
            ),
            hide_index=True,
            alt="Four hard eligibility rules applied before a delivery swing entry alert",
        )
        st.warning(
            "Research and alerting only—not investment advice. Historical results and fee estimates "
            "do not guarantee future outcomes. Review live quotes, exchange charges, liquidity, and "
            "your broker's current tariff before acting."
        )

if scanner_tab.open:
    with scanner_tab:
        st.subheader("Nifty 100 scan")
        if free_slots == 0:
            st.info("All slots are occupied; 0 daily checks needed. The scan is disabled and no new entry alerts will be generated.")
        else:
            token = _upstox_token()
            if not token:
                st.info("No Upstox token is configured locally; daily candles will use Yahoo Finance automatically.")
            send_alerts = st.checkbox("Send passed candidates to Telegram", value=False)
            in_confirmation_window = clock_time(15, 0) <= datetime.now(IST).time() <= clock_time(15, 25)
            if not in_confirmation_window:
                st.info("The hard Gate 3 confirmation window is 3:00–3:25 PM IST. New entry scans are disabled outside that window.")
            if st.button(
                "Run four-gate scan",
                type="primary",
                icon=":material/search:",
                disabled=not in_confirmation_window,
            ):
                try:
                    with st.spinner("Loading Nifty 100 and daily candles from available data sources…"):
                        candidates, failures = scan_nifty100(
                            state,
                            UpstoxService(token) if token else None,
                            confirmed_at=datetime.now(IST),
                        )
                    if failures:
                        st.warning(f"{len(failures)} symbols could not be checked. See the details below.")
                        with st.expander("Scan warnings"):
                            for failure in failures:
                                st.write(failure)
                    if not candidates:
                        st.info("No symbol passed all four hard gates at this confirmation time.")
                    for candidate in candidates:
                        st.caption(
                            f"OHLCV source for {candidate['symbol']}: {candidate['data_source']} · "
                            f"Nifty 50 source: {candidate['market_data_source']}."
                        )
                        st.success(
                            f"{candidate['symbol']} passed all hard gates · "
                            f"entry reference {_currency(candidate['entry_price'])} · "
                            f"stop {_currency(candidate['stop_price'])} · "
                            f"fee-adjusted target hurdle {_currency(candidate['target_price'])}."
                        )
                        advisory = build_advisory(candidate["history"], candidate["symbol"])
                        st.metric(
                            f"{candidate['symbol']} pullback probability",
                            f"{advisory.pullback_probability:.1f}%",
                            delta_description=advisory.probability_source,
                        )
                        if advisory.caution_flags:
                            st.warning(f"News event caution: {', '.join(advisory.caution_flags)}")
                        if advisory.sentiment_polarity is not None:
                            st.caption(f"Recent headline polarity: {advisory.sentiment_polarity:+.3f} (VADER; advisory only)")
                        if advisory.news_warning:
                            st.warning(advisory.news_warning)
                        if advisory.headlines:
                            st.dataframe(
                                pd.DataFrame({"Recent headlines": advisory.headlines}),
                                hide_index=True,
                                alt=f"Recent news headlines about {candidate['symbol']}",
                            )
                        if send_alerts:
                            telegram_token = _secret("TELEGRAM_BOT_TOKEN")
                            telegram_chat_id = _secret("TELEGRAM_CHAT_ID")
                            try:
                                send_telegram_alert(candidate, token=telegram_token, chat_id=telegram_chat_id)
                            except (ValueError, RuntimeError) as exc:
                                st.error(str(exc))
                except (ValueError, RuntimeError, UpstoxAPIError) as exc:
                    st.error(f"Scan failed: {exc}")

        st.subheader("Standalone advisory")
        symbol = st.text_input("NSE symbol for advisory", value="BEL", max_chars=24)
        if st.button("Score selected symbol", icon=":material/insights:"):
            normalized_symbol = symbol.strip().upper()
            token = _upstox_token()
            try:
                try:
                    symbol_key = _load_instrument_map(token).get(normalized_symbol) if token else None
                except UpstoxAPIError as exc:
                    symbol_key = None
                    st.warning(f"Upstox instrument lookup failed; using Yahoo Finance: {exc}")
                history = _load_history(normalized_symbol, symbol_key, 5, token)
                st.caption(f"OHLCV source: {history.source}; {len(history.history):,} daily sessions.")
                advisory = build_advisory(history.history, normalized_symbol)
                st.metric("Pullback probability", f"{advisory.pullback_probability:.1f}%", delta_description=advisory.probability_source)
                if advisory.caution_flags:
                    st.warning(f"News event caution: {', '.join(advisory.caution_flags)}")
                if advisory.news_warning:
                    st.warning(advisory.news_warning)
                if advisory.headlines:
                    st.caption(f"VADER headline polarity: {advisory.sentiment_polarity:+.3f}")
                    st.dataframe(
                        pd.DataFrame({"Recent headlines": advisory.headlines}),
                        hide_index=True,
                        alt=f"Recent news headlines about {normalized_symbol}",
                    )
            except (ValueError, RuntimeError, UpstoxAPIError) as exc:
                st.error(f"Advisory could not be calculated: {exc}")

if backtest_tab.open:
    with backtest_tab:
        st.subheader("Cost-adjusted daily OHLCV backtest")
        st.caption("Daily OHLCV downloads automatically. Entry is at the next session open; no intraday or F&O data is used.")
        symbol_col, period_col = st.columns(2)
        with symbol_col:
            backtest_symbol = st.text_input("Nifty 100 equity symbol", value="BEL", max_chars=24, key="backtest_symbol")
        with period_col:
            history_years = st.selectbox("Daily history", [3, 5, 10], index=1, format_func=lambda value: f"{value} years")
        capital_col, slots_col, slip_col = st.columns(3)
        with capital_col:
            backtest_capital = st.number_input(
                "Capital per slot (₹)", min_value=1_000, max_value=1_000_000,
                value=int(slot_capital), step=1_000, key="backtest_capital",
            )
        with slots_col:
            backtest_slots = st.number_input(
                "Delivery slots", min_value=1, max_value=10, value=2, step=1,
                key="backtest_slots",
            )
        with slip_col:
            slippage_bps = st.number_input(
                "Slippage (basis points per fill)", min_value=0, max_value=100,
                value=5, step=1, key="backtest_slippage",
            )
        if st.button("Fetch candles & run backtest", type="primary", icon=":material/play_arrow:"):
            token = _upstox_token()
            normalized_symbol = backtest_symbol.strip().upper()
            try:
                try:
                    instrument_map = _load_instrument_map(token) if token else {}
                except UpstoxAPIError as exc:
                    instrument_map = {}
                    st.warning(f"Upstox instrument lookup failed; using Yahoo Finance: {exc}")
                stock_result = _load_history(
                    normalized_symbol,
                    instrument_map.get(normalized_symbol),
                    int(history_years),
                    token,
                )
                market_result = _load_history("^NSEI", "NSE_INDEX|Nifty 50", int(history_years), token)
                result = run_backtest(
                    stock_result.history,
                    market_result.history,
                    slot_capital=float(backtest_capital),
                    slots=int(backtest_slots),
                    slippage_bps=float(slippage_bps),
                )
                st.caption(
                    f"{normalized_symbol}: {stock_result.source} · Nifty 50: {market_result.source} · "
                    f"{len(stock_result.history):,} / {len(market_result.history):,} daily sessions."
                )
                metrics = result.summary()
                with st.container(horizontal=True):
                    st.metric("Net P&L", _currency(float(metrics["net_pnl"])))
                    st.metric("Win rate", f"{float(metrics['win_rate']):.1%}")
                    factor = float(metrics["profit_factor"])
                    st.metric("Profit factor", "∞" if factor == float("inf") else f"{factor:.2f}")
                    st.metric("Max drawdown", f"{float(metrics['max_drawdown']):.1%}")
                    st.metric("Closed trades", f"{int(metrics['closed_trades'])}")
                if not result.trades.empty:
                    st.dataframe(result.trades, hide_index=True, alt="Completed trades with delivery fees and net profit or loss")
                else:
                    st.info("No closed trades were generated by this sample. Net P&L includes marked-to-market open positions.")
                equity_frame = result.equity_curve.rename("Portfolio equity").rename_axis("Date").reset_index()
                st.echarts_chart(
                    {
                        "dataset": {"source": equity_frame},
                        "tooltip": {"trigger": "axis", "valueFormatter": "₹%.2f"},
                        "xAxis": {"type": "time"},
                        "yAxis": {"type": "value"},
                        "dataZoom": [{"type": "inside"}, {"type": "slider"}],
                        "series": [{"type": "line", "showSymbol": False, "encode": {"x": "Date", "y": "Portfolio equity"}}],
                    },
                    alt="Backtest portfolio equity after estimated fees and slippage",
                )
            except (ValueError, RuntimeError, UpstoxAPIError) as exc:
                st.error(f"Backtest data or calculation error: {exc}")

if upstox_tab.open:
    with upstox_tab:
        st.subheader("Upstox read-only account and market data")
        st.caption("Uses OAuth bearer-token API access from Streamlit secrets or environment variables. No static IP allowlist is assumed; no order endpoint is called.")
        token = _upstox_token()
        instrument_key = st.text_input("Upstox instrument key", value="NSE_EQ|INE263A01024", key="reader_instrument")
        service = UpstoxService(token) if token else None
        quote_col, history_col = st.columns(2)
        with quote_col:
            if st.button("Read quote", icon=":material/price_check:", disabled=service is None):
                if service is not None:
                    try:
                        st.json(service.quote(instrument_key))
                    except UpstoxAPIError as exc:
                        st.error(str(exc))
        with history_col:
            reader_symbol = st.text_input("Nifty 100 symbol for daily history", value="BEL", key="reader_symbol")
            if st.button("Read daily history", icon=":material/show_chart:"):
                try:
                    symbol = reader_symbol.strip().upper()
                    try:
                        mapping = _load_instrument_map(token) if token else {}
                    except UpstoxAPIError as exc:
                        mapping = {}
                        st.warning(f"Upstox instrument lookup failed; using Yahoo Finance: {exc}")
                    result = _load_history(symbol, mapping.get(symbol), 1, token)
                    st.caption(f"Daily history source: {result.source}")
                    st.dataframe(result.history.tail(20), alt=f"Most recent daily OHLCV bars for {symbol}")
                except (ValueError, RuntimeError, UpstoxAPIError) as exc:
                    st.error(str(exc))
        if service is None:
            st.info("Upstox account readers need an Upstox Analytics token. Historical candles remain available through Yahoo Finance.")
        else:
            holdings_col, gtt_col = st.columns(2)
            with holdings_col:
                if st.button("Read delivery holdings", icon=":material/account_balance_wallet:"):
                    try:
                        holdings = service.holdings()
                        st.dataframe(pd.DataFrame(holdings), hide_index=True, alt="Read-only Upstox long-term cash-equity holdings")
                    except UpstoxAPIError as exc:
                        st.error(str(exc))
            with gtt_col:
                if st.button("Read GTT orders", icon=":material/notifications_active:"):
                    try:
                        orders = service.gtt_orders()
                        st.dataframe(pd.DataFrame(orders), hide_index=True, alt="Read-only Upstox good-till-triggered orders")
                    except UpstoxAPIError as exc:
                        st.error(str(exc))

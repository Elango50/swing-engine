"""Streamlit dashboard for the read-only, four-gate Nifty 100 strategy."""

from datetime import datetime
from datetime import time as clock_time
import os
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from core.advisory import build_advisory
from core.backtest import load_nifty100_backtest_data, run_backtest
from core.costs import estimate_delivery_costs, minimum_target_for_rr, position_metrics
from core.data_loader import (
    HistoryResult,
    load_daily_histories,
    load_daily_history,
    resolve_instrument_keys,
)
from core.gates import ScanFunnel, atr_series
from core.scanner import NIFTY50_KEY, scan_nifty100, send_telegram_alert
from core.upstox_service import UpstoxAPIError, UpstoxService

load_dotenv(Path(__file__).resolve().parent / ".env")

IST = ZoneInfo("Asia/Kolkata")
DEFAULT_TRADE_CAPITAL = 25_000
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


@st.cache_data(ttl=900, max_entries=32)
def _load_history_batch(
    symbols: tuple[str, ...],
    instrument_keys: tuple[str | None, ...],
    years: int,
    token: str,
) -> tuple[dict[str, HistoryResult], dict[str, str]]:
    service = UpstoxService(token) if token else None
    return load_daily_histories(
        symbols,
        instrument_keys=dict(zip(symbols, instrument_keys)),
        years=years,
        upstox=service,
    )


@st.cache_data(ttl=86400, max_entries=2)
def _load_instrument_map(token: str) -> dict[str, str]:
    if not token:
        return {}
    return resolve_instrument_keys(UpstoxService(token))


def _currency(value: float) -> str:
    return f"₹{value:,.2f}"


def _render_ticket_metrics(
    *,
    quantity: int,
    allocated_cash: float,
    stop: float,
    trailing_gap: float,
    target: float,
    fees: float,
    net_profit: float,
    net_reward_to_risk: float,
) -> None:
    with st.grid("auto", min_column_width=145, gap="small"):
        st.metric("Quantity", f"{quantity}")
        st.metric("Allocated cash", _currency(allocated_cash))
        st.metric("Initial stop-loss", _currency(stop))
        st.metric("2.0× ATR(14) trail gap", _currency(trailing_gap))
        st.metric("Target", _currency(target))
        st.metric("Round-trip fees", _currency(fees))
        st.metric("Net profit at target", _currency(net_profit))
        st.metric("Net reward-to-risk", f"{net_reward_to_risk:.2f}:1")


def _render_scan_funnel(funnel: ScanFunnel) -> None:
    st.subheader("Gate-by-gate funnel")
    with st.container(horizontal=True, gap="small"):
        st.metric("Loaded", funnel.loaded, border=True)
        st.metric("Gate 1 · Regime", funnel.gate1_regime, border=True)
        st.metric("Gate 2 · Stage 2", funnel.gate2_stage2, border=True)
        st.metric("Gate 3 · Pullback", funnel.gate3_pullback, border=True)
        st.metric("Gate 4 · RR / fees", funnel.gate4_rr_fees, border=True)

    nifty_close = (
        f"{funnel.nifty50_close:,.2f}" if funnel.nifty50_close is not None else "N/A"
    )
    nifty_sma50 = (
        f"{funnel.nifty50_sma50:,.2f}" if funnel.nifty50_sma50 is not None else "N/A"
    )
    distribution_days = (
        str(funnel.distribution_days_25)
        if funnel.distribution_days_25 is not None
        else "N/A"
    )
    st.caption(
        f"Gate 1 diagnostics · Nifty 50 close: {nifty_close} · "
        f"50-DMA: {nifty_sma50} · distribution days (25 sessions): {distribution_days}. "
        "Loaded counts symbols with valid OHLCV; missing or stale candles appear in scan warnings."
    )


st.title("Nifty 100 swing engine", icon=":material/query_stats:")
st.caption(
    "Stateless four-gate scanner, backtester, and delivery order-ticket calculator. "
    "Upstox read-only · no F&O, intraday, or order placement."
)

trade_capital = float(
    st.number_input(
        "Trade Capital (₹)",
        min_value=5_000,
        max_value=100_000,
        value=DEFAULT_TRADE_CAPITAL,
        step=1_000,
        key="trade_capital",
    )
)
st.caption("Whole-share quantity is floor(trade capital ÷ entry price); sizing never places or locks an order.")

with st.grid("auto", min_column_width=170, gap="small"):
    st.metric("Trade capital", _currency(trade_capital))
    st.metric("Scheduled scans", "3:05 PM · 4:00 PM IST")
    st.metric("Current session", datetime.now(IST).strftime("%d %b · %I:%M %p IST"))

order_ticket_tab, scanner_tab, backtest_tab, upstox_tab = st.tabs(
    ["Order ticket", "Scanner & advisory", "Backtester", "Upstox reader"],
    on_change="rerun",
)

if order_ticket_tab.open:
    with order_ticket_tab:
        st.subheader("Delivery order-ticket calculator")
        st.caption(
            "Uses the latest daily close unless you enter a reference price. "
            "Initial stop is 4% below entry; the 2.0× ATR(14) trail activates after a 6% favorable move."
        )
        symbol_col, price_col = st.columns(2)
        with symbol_col:
            ticket_symbol = st.text_input("Nifty 100 symbol", value="BEL", max_chars=24, key="ticket_symbol")
        with price_col:
            entry_override = st.number_input(
                "Entry price override (₹; 0 uses latest close)",
                min_value=0.0,
                value=0.0,
                step=0.05,
                format="%.2f",
                key="ticket_entry_override",
            )
        if st.button("Calculate delivery ticket", type="primary", icon=":material/calculate:"):
            normalized_symbol = ticket_symbol.strip().upper()
            token = _upstox_token()
            try:
                try:
                    instrument_map = _load_instrument_map(token) if token else {}
                except UpstoxAPIError as exc:
                    instrument_map = {}
                    st.warning(f"Upstox instrument lookup failed; using Yahoo Finance: {exc}")
                result = _load_history(
                    normalized_symbol,
                    instrument_map.get(normalized_symbol),
                    1,
                    token,
                )
                entry = float(entry_override) if entry_override > 0 else float(result.history["close"].iloc[-1])
                atr14 = float(atr_series(result.history).iloc[-1])
                if atr14 <= 0:
                    raise ValueError("ATR(14) must be positive to calculate a trailing gap.")
                stop = entry * 0.96
                target = max(entry * 1.085, minimum_target_for_rr(trade_capital, entry, stop))
                metrics = position_metrics(trade_capital, entry, stop, target)
                quantity = int(metrics["quantity"])
                if quantity <= 0:
                    st.error("Trade capital is too small to buy one whole share at this entry price.")
                else:
                    fees = estimate_delivery_costs(entry, target, quantity)
                    st.caption(
                        f"{normalized_symbol} · entry reference {_currency(entry)} · "
                        f"daily history: {result.source} · latest bar {result.history.index[-1].date()}."
                    )
                    _render_ticket_metrics(
                        quantity=quantity,
                        allocated_cash=float(metrics["allocated_cash"]),
                        stop=stop,
                        trailing_gap=2.0 * atr14,
                        target=target,
                        fees=fees.total,
                        net_profit=float(metrics["net_reward"]),
                        net_reward_to_risk=float(metrics["net_reward_to_risk"]),
                    )
                    st.caption(
                        f"Estimated stop-loss risk: {_currency(float(metrics['stop_loss_risk']))}. "
                        "Review the live quote and fees before placing any order manually."
                    )
                    with st.expander(f"Delivery charge breakdown · {_currency(fees.total)}"):
                        st.table(
                            {
                                "Buy brokerage": _currency(fees.buy_brokerage),
                                "Sell brokerage": _currency(fees.sell_brokerage),
                                "STT (buy + sell)": _currency(fees.stt),
                                "Stamp duty (buy)": _currency(fees.stamp_duty),
                                "NSE transaction charges": _currency(fees.exchange_charges),
                                "SEBI turnover charges": _currency(fees.sebi_charges),
                                "GST": _currency(fees.gst),
                                "CDSL DP debit (sell)": _currency(fees.cdsl_dp_debit),
                            },
                            alt="Estimated round-trip delivery charges for this order ticket",
                        )
            except (ValueError, RuntimeError, UpstoxAPIError) as exc:
                st.error(f"Order ticket could not be calculated: {exc}")

        st.subheader("4-gate checklist")
        gates = [
            ("Gate 1 · Nifty 50 regime", "Close above 50-DMA; fewer than five distribution days in 25 sessions."),
            ("Gate 2 · Stage 2 trend", "Close > SMA(50) > SMA(150) > SMA(200), rising SMA(200), relative strength."),
            ("Gate 3 · Pullback / VCP", "Green close in upper range, quiet volume, higher swing low, near 50-DMA."),
            ("Gate 4 · Risk / fees", "2–4.5% stop, ≥8.5% target, net R:R ≥2.5:1; 2× ATR trail after +6%."),
        ]
        with st.grid("auto", min_column_width=220, gap="small"):
            for name, description in gates:
                with st.container(border=True):
                    st.markdown(f"**{name}**")
                    st.caption(description)
        st.warning(
            "Research and alerting only—not investment advice. Historical results and fee estimates "
            "do not guarantee future outcomes. Review live quotes, exchange charges, liquidity, and "
            "your broker's current tariff before acting."
        )

if scanner_tab.open:
    with scanner_tab:
        st.subheader("Nifty 100 scan")
        now = datetime.now(IST)
        live_window = clock_time(15, 0) <= now.time() <= clock_time(15, 25)
        scan_mode = "live" if live_window else "eod" if now.time() >= clock_time(15, 30) else None
        dry_run_enabled = False
        if scan_mode is None:
            st.info("Manual scans are available from 3:00–3:25 PM IST or after 3:30 PM IST.")
            dry_run_enabled = st.checkbox(
                "Enable temporary dry-run scan",
                value=False,
                help="Uses the latest completed session for testing. Telegram alerts are disabled.",
                key="temporary_dry_run_scan",
            )
            if dry_run_enabled:
                st.warning("Test mode: this evaluates the latest completed daily candles and will not send Telegram alerts.")
        elif scan_mode == "eod":
            st.caption("End-of-day mode checks today's completed daily candles.")
        else:
            st.caption("Live mode requires fresh Upstox quotes; historical-only data cannot qualify a live setup.")
            token_configured = bool(_upstox_token())
            if not token_configured:
                st.warning("Configure an Upstox token to enable live scans; historical Yahoo data alone is not sufficient.")
        send_alerts = (
            st.checkbox("Send passed candidates to Telegram", value=False)
            if scan_mode is not None
            else False
        )
        if st.button(
            "Run temporary dry-run scan" if dry_run_enabled else "Run four-gate scan",
            type="primary",
            icon=":material/search:",
            disabled=(scan_mode is None and not dry_run_enabled)
            or (scan_mode == "live" and not _upstox_token()),
        ):
            try:
                token = _upstox_token()
                confirmation_time = now
                if dry_run_enabled:
                    with st.spinner("Finding the latest completed Nifty 50 session…"):
                        index_result = _load_history("^NSEI", NIFTY50_KEY, 2, token)
                    session_date = index_result.history.index[-1].date()
                    confirmation_time = datetime.combine(session_date, clock_time(16, 0), tzinfo=IST)
                    st.caption(f"Dry-run session: {session_date}. Telegram alerts are disabled.")
                with st.spinner("Loading the Nifty 100 daily candles in batches…"):
                    candidates, failures, funnel = scan_nifty100(
                        UpstoxService(token) if token else None,
                        trade_capital=trade_capital,
                        confirmed_at=confirmation_time,
                        mode="eod" if dry_run_enabled else scan_mode,
                    )
                if failures:
                    st.warning(f"{len(failures)} symbols could not be checked. See the details below.")
                    with st.expander("Scan warnings"):
                        for failure in failures:
                            st.write(failure)
                if candidates:
                    st.success(f"{len(candidates)} symbol(s) passed all four hard gates.")
                else:
                    st.info("No symbol passed all four hard gates in this scan.")
                _render_scan_funnel(funnel)
                for candidate in candidates:
                    with st.container(border=True):
                        st.subheader(f"{candidate['symbol']} · {candidate['confirmation_mode']} setup")
                        st.caption(
                            f"Equity history: {candidate['data_source']} · "
                            f"Nifty 50: {candidate['market_data_source']}."
                        )
                        _render_ticket_metrics(
                            quantity=candidate["quantity"],
                            allocated_cash=candidate["allocated_cash"],
                            stop=candidate["stop_price"],
                            trailing_gap=candidate["trailing_gap"],
                            target=candidate["target_price"],
                            fees=candidate["estimated_costs"],
                            net_profit=candidate["net_profit_at_target"],
                            net_reward_to_risk=candidate["net_reward_to_risk"],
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
                            try:
                                send_telegram_alert(
                                    candidate,
                                    token=_secret("TELEGRAM_BOT_TOKEN"),
                                    chat_id=_secret("TELEGRAM_CHAT_ID"),
                                )
                                st.success("Telegram review ticket sent.")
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
        st.subheader("Five-year cost-adjusted Nifty 100 backtest")
        st.caption(
            "Downloads auto-adjusted daily OHLCV for the current Nifty 100 universe and Nifty 50 in one Yahoo Finance batch. "
            "The local Parquet cache is reused for 24 hours. Trade Capital is allocated per position; at most two "
            "positions are open, for a ₹50,000 default exposure."
        )
        if st.button(
            "Fetch five-year data & run portfolio backtest",
            type="primary",
            icon=":material/play_arrow:",
        ):
            try:
                with st.spinner("Loading the five-year adjusted OHLCV batch and simulating trades..."):
                    data = load_nifty100_backtest_data()
                    result = run_backtest(
                        data.stock_histories,
                        data.market_history,
                        trade_capital=trade_capital,
                        max_open_trades=2,
                        slippage_bps=10,
                    )
                expected_equities = len(data.requested_symbols) - 1
                cache_status = "24-hour cache hit" if data.cache_hit else "cache refreshed"
                st.caption(
                    f"Loaded {len(data.stock_histories)} of {expected_equities} equity histories · "
                    f"Nifty 50 benchmark included · {cache_status}."
                )
                if data.missing_symbols:
                    st.warning(
                        f"{len(data.missing_symbols)} Nifty 100 symbols were unavailable in the Yahoo Finance batch."
                    )
                    with st.expander("Unavailable symbols"):
                        st.write(", ".join(data.missing_symbols))

                metrics = result.summary()
                diagnostics = result.trade_diagnostics()
                factor = float(metrics["profit_factor"])
                with st.grid("auto", min_column_width=145, gap="small"):
                    st.metric("Total Trades", int(metrics["total_trades"]), border=True)
                    st.metric("Win Rate (%)", f"{float(metrics['win_rate']):.1%}", border=True)
                    st.metric(
                        "Profit Factor",
                        "∞" if factor == float("inf") else f"{factor:.2f}",
                        border=True,
                    )
                    st.metric(
                        "Net P&L After All Fees (₹)",
                        _currency(float(metrics["net_pnl"])),
                        border=True,
                    )
                    st.metric(
                        "Max Drawdown (%)",
                        f"{abs(float(metrics['max_drawdown'])):.1%}",
                        border=True,
                    )

                average_winner = diagnostics["average_winner_pct"]
                average_loser = diagnostics["average_loser_pct"]
                average_holding = diagnostics["average_holding_days"]
                diagnostics_table = pd.DataFrame(
                    [
                        {
                            "Profit Factor": "∞" if factor == float("inf") else f"{factor:.2f}",
                            "Net P&L After Fees (₹)": _currency(float(metrics["net_pnl"])),
                            "Average winner (%)": (
                                f"{float(average_winner):+.2f}%" if average_winner is not None else "N/A"
                            ),
                            "Average loser (%)": (
                                f"{float(average_loser):.2f}%" if average_loser is not None else "N/A"
                            ),
                            "Average holding days": (
                                f"{float(average_holding):.1f}" if average_holding is not None else "N/A"
                            ),
                            "Total Upstox fees paid (₹)": _currency(float(diagnostics["total_fees"] or 0.0)),
                        }
                    ]
                )
                st.subheader("Trade diagnostics")
                st.dataframe(
                    diagnostics_table,
                    hide_index=True,
                    alt="Profit factor, net P&L, average winner and loser returns, average holding days, and total estimated Upstox fees",
                )

                st.subheader("Split-period comparison")
                period_results = result.period_comparison()
                period_table = pd.DataFrame(
                    {
                        "Period": period_results["period"],
                        "Trades": period_results["total_trades"],
                        "Win Rate": period_results["win_rate"].map(lambda value: f"{value:.1%}"),
                        "Profit Factor": period_results["profit_factor"].map(
                            lambda value: "∞" if value == float("inf") else f"{value:.2f}"
                        ),
                        "Net P&L After All Fees (₹)": period_results["net_pnl"].map(_currency),
                        "Max Drawdown": period_results["max_drawdown"].map(
                            lambda value: f"{abs(value):.1%}"
                        ),
                    }
                )
                st.dataframe(
                    period_table,
                    hide_index=True,
                    alt="Backtest performance comparison for 2021–2023 and 2024–2026",
                )

                equity_figure = go.Figure(
                    go.Scatter(
                        x=result.equity_curve.index,
                        y=result.equity_curve.values,
                        mode="lines",
                        name="Portfolio equity",
                        line={"width": 2},
                        hovertemplate="%{x|%Y-%m-%d}<br>₹%{y:,.2f}<extra></extra>",
                    )
                )
                equity_figure.update_layout(
                    title="Portfolio equity after slippage and delivery fees",
                    xaxis_title="Date",
                    yaxis_title="Equity (₹)",
                    yaxis_tickformat=",.0f",
                    hovermode="x unified",
                )
                st.plotly_chart(
                    equity_figure,
                    width="stretch",
                    alt="Five-year portfolio equity curve after estimated delivery fees and slippage",
                )

                st.subheader("Recent closed trades")
                if not result.trades.empty:
                    recent_trades = result.trades.sort_values("exit_date", ascending=False).head(20)
                    st.dataframe(
                        recent_trades,
                        hide_index=True,
                        alt="Most recent closed trades with exit reason, fees, and net profit or loss",
                    )
                else:
                    st.info("No closed trades were generated by this five-year sample.")
                st.caption(
                        "Signals are evaluated and approximated as entries at the same daily close, with 0.10% "
                        "slippage per side; daily OHLCV cannot reproduce the exact 3:15 PM quote. Trailing stops "
                        "activate after a 6% favorable move and use 2× ATR(14); positions exit after at most 45 "
                        "subsequent trading sessions. Stops are checked before targets, and open positions are "
                        "force-closed on the last available close. Current Nifty 100 constituents are used for the "
                        "full history, so historical universe membership may introduce survivorship bias."
                )
            except (OSError, ValueError, RuntimeError) as exc:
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

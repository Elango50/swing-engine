# Swing Engine — stateless Nifty 100 delivery

A free-to-host, mobile-responsive Streamlit dashboard and GitHub Actions scanner for a deterministic four-gate Nifty 100 swing setup. It is stateless: there is no `slots_state.json`, saved holding, or slot-locking logic. The Upstox integration is **read-only** and never places, modifies, or cancels an order. This project is research/alert software, not investment advice.

## What is included

- One `Trade Capital (₹)` input (default ₹25,000; adjustable from ₹5,000 to ₹1,00,000) shared by the ticket calculator, scanner, and backtester.
- A delivery order-ticket calculator with whole-share quantity, 4% initial stop-loss, 2× ATR(14) trailing gap activated after a 6% favorable move, target at least 8.5% with net reward-to-risk at least 2.5:1, estimated round-trip fees, and net profit at target.
- Four deterministic hard gates using `pandas-ta-classic`; advisory XGBoost probability and VADER headline sentiment cannot override those gates.
- Each scan reports a funnel with valid OHLCV loaded, Gate 1 status and Nifty 50 diagnostics, and cumulative Gate 2–4 pass counts in the dashboard and Actions logs.
- Automatic daily OHLCV retrieval through `core/data_loader.py`: Upstox Historical Candle V3 for scanner data and batched Yahoo Finance (`SYMBOL.NS`, `^NSEI`) fallback/history.
- Five-year, cost-adjusted Nifty 100 portfolio backtester using one `yfinance` batch with `auto_adjust=True`, a 24-hour local Parquet cache, signal-day close entries, at most two ₹25,000 positions by default, 0.10% slippage per side, 2× ATR trailing after +6%, and a 45-session maximum hold.
- Upstox read-only historical candles, quotes, delivery holdings, and GTT readers; qualifying scanner tickets are sent to Telegram for manual review.
- Weekday GitHub Actions scans at 3:05 PM IST (`09:35 UTC`) and 4:00 PM IST (`10:30 UTC`), plus manual dispatch. The 4:00 PM run uses today's completed daily candles.
- Responsive metric and checklist grids that reflow on narrow/mobile screens.

## Strategy rules

1. **Nifty 50 regime:** close above SMA(50); fewer than five distribution days in the trailing 25 sessions. A distribution day is a close down at least 0.2% on higher volume than the prior session. If the broker feed does not supply usable index volume, Gate 1 fails closed rather than treating missing volume as zero distribution days.
2. **Stage 2:** close > SMA(50) > SMA(150) > SMA(200), SMA(200) rising over 20 sessions, close at least 30% above the trailing 252-session low and no more than 25% below its 252-session high, and six-month return above Nifty 50.
3. **Pullback / VCP:** green latest daily bar, close in the upper 40% of its range, volume no more than 90% of the *prior* 20-session average, low above the prior 10-session swing low, and close within 6% of SMA(50). The 3:05 PM run requires a live confirmation from 3:00–3:25 PM IST; the 4:00 PM run checks today's completed daily candle.
4. **Risk / fees:** stop is 2–4.5% below entry; trailing gap is 2× ATR(14), activated after a 6% favorable move; target is at least 8.5% above entry and estimated net reward-to-risk is at least 2.5:1.

The scanner has no saved portfolio state or capacity limit. GitHub Actions is configured to request scans at 3:05 PM and 4:00 PM IST on weekdays, but GitHub's free scheduler is best-effort and may delay or disable scheduled workflows; it is not a continuous real-time service. The 3:05 PM run requires an Upstox token, a valid instrument map, and fresh current-session quotes. It fails closed rather than qualifying candidates from stale Yahoo history. The 4:00 PM run only qualifies symbols with current-session completed candles; Yahoo is a fallback only when it has published that session's candle. Manual scans offer `live` or `eod` mode with the same freshness rules. Telegram credentials are required if a scan finds candidates; missing credentials fail the job instead of silently reporting an alert as sent.

## Run locally (Windows PowerShell)

```powershell
cd D:\dev\swing-engine-web
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
# Optional: create a `.env` file in the project root for Upstox access.
# It is gitignored; Yahoo Finance works for historical data without a token.
python -m streamlit run app.py
```

For local Upstox access, put your read-only token in the project-root `.env` file:

```dotenv
UPSTOX_ACCESS_TOKEN=your_read_only_upstox_token
```

`UPSTOX_ANALYTICS_TOKEN` is also accepted. Values already set in the shell take precedence over `.env`; keep the file private and never commit it.

In Streamlit Community Cloud, deploy this repository with `app.py` as the entry point. Add Upstox and Telegram credentials in **App settings → Secrets** (TOML). Without an Upstox token, historical OHLCV and backtesting continue through Yahoo Finance:

```toml
UPSTOX_ANALYTICS_TOKEN = "..."
UPSTOX_ACCESS_TOKEN = "..."
TELEGRAM_BOT_TOKEN = "..."
TELEGRAM_CHAT_ID = "..."
```

Upstox values are optional for historical data and backtesting. The 3:05 PM live scan requires `UPSTOX_ANALYTICS_TOKEN` or `UPSTOX_ACCESS_TOKEN`; if current-session quotes cannot be verified, it refuses to emit candidates. The 4:00 PM scan can use Upstox or Yahoo history, but only when the current-session daily candle is available. The token expires according to the broker's OAuth policy; refresh/replace it when required. For GitHub Actions, configure `UPSTOX_ANALYTICS_TOKEN` or `UPSTOX_ACCESS_TOKEN`, plus `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`, as repository Actions secrets. Do not commit `.env` or `.streamlit/secrets.toml`.

The API client uses normal bearer-token OAuth requests and does not rely on a fixed outbound IP, so it can run from a changing Jio IP or GitHub-hosted runner. Configure only read scopes for the Upstox app. The bot does not call any order-write endpoint. Streamlit Community Cloud serves the interactive dashboard; it does not keep a background scanner running when the app is idle.

## Automatic backtesting data

In the Backtester tab, press **Fetch five-year data & run portfolio backtest**. The app downloads all current Nifty 100 constituents plus `^NSEI` in one `yfinance` batch with adjusted prices and caches the result in `data/backtest_cache.parquet` for 24 hours. Signals are evaluated at each daily close and approximated as entries at that same close with 0.10% slippage per side; daily OHLCV cannot reproduce the exact 3:15 PM quote. The simulation allocates the selected Trade Capital per position, caps concurrent positions at two, applies a 2× ATR trailing stop after a 6% favorable move, and exits after 45 subsequent sessions at the latest close if no stop or target was reached. Trailing updates are applied only to subsequent bars. If a bar touches both stop and target, the stop is assumed first. Any open trades are force-closed on the last available close. Drawdown uses the full two-slot capital base. The Backtester reports total trades, win rate, profit factor, net P&L after delivery fees, maximum drawdown, average winner and loser returns, average holding days, total fees, the 2021–2023 / 2024–2026 comparison, an equity curve, and recent closed trades.

The cache uses the current Nifty 100 constituent list across the full five-year history; historical membership changes are not reconstructed, so results have survivorship bias. Missing Yahoo symbols are listed in the Backtester instead of being silently treated as loaded.

## Fee model and caveats

The estimate includes ₹20 brokerage per leg, 0.1% STT on both legs, 0.015% buy stamp duty, 0.00307% NSE transaction charges, 0.0001% SEBI turnover charges, 18% GST on brokerage/exchange/SEBI/DP charges, and an ₹18.59 CDSL delivery debit on sell. These are explicit assumptions, not a broker bill; update the constants in `core/costs.py` if the broker/exchange tariff changes. Backtest slippage is modeled separately at 0.10% on both entry and exit.

Price history and quotes are subject to Upstox/Yahoo availability, rate limits, and exchange holidays. Upstox Historical Candle V3 provides the recent official bars; Yahoo history extends multi-year backtests and can run without an Upstox token. The scheduled scan resolves current Nifty 100 constituents from the published NSE Indices file. If the Upstox instrument map is unavailable, the 3:05 PM live scan fails visibly; the 4:00 PM scan can use Yahoo `.NS` history only if a current-session candle exists. If the constituent list itself is unavailable or materially incomplete, the scan fails visibly rather than silently scanning a partial universe.

## Validate

```powershell
python -m pytest -q
```

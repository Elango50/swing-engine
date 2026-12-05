# Swing Engine — Nifty 100 cash-equity delivery

A free-to-host Streamlit dashboard and GitHub Actions scanner for a deterministic four-gate Nifty 100 swing setup. The Upstox integration is **read-only**: it reads daily candles, quotes, delivery holdings, and GTT orders; it never places, modifies, or cancels an order. This project is research/alert software, not investment advice.

## What is included

- Two ₹25,000 slots (₹50,000 total) with BEL prefilled at 60 shares / ₹415, its active OCO GTT reference, trailing stop, and target; Slot 2 is cash with a SUNPHARMA watchlist.
- Live per-slot sizing selector and a custom amount. The app recomputes whole-share quantity, allocated cash, estimated NSE/Upstox delivery charges, stop-risk, and net reward-to-risk without changing actual held shares.
- Four deterministic hard gates using `pandas-ta-classic`; advisory XGBoost probability and VADER headline sentiment cannot override those gates.
- Automatic daily OHLCV retrieval: Upstox Historical Candle V3 for recent official candles, Yahoo Finance (`SYMBOL.NS`, `^NSEI`) as the no-token/failure fallback and for multi-year history; recent Upstox rows take precedence when histories overlap.
- Daily-bar backtester with one-click automatic data fetch (1, 3, or 5 years), next-session-open entries, two configurable slots, conservative stop/target handling, 1.5× ATR trailing after +5%, estimated delivery costs, and slippage.
- Upstox read-only historical candles, quote, long-term holdings, and GTT readers; optional Telegram alert hook.
- Scheduled weekday GitHub Actions workflows at 3:05 PM IST (`09:35 UTC`) and 4:00 PM IST (`10:30 UTC`), plus manual dispatch.

## Strategy rules

1. **Nifty 50 regime:** close above SMA(50); fewer than five distribution days in the trailing 25 sessions. A distribution day is a close down at least 0.2% on higher volume than the prior session. If the broker feed does not supply usable index volume, Gate 1 fails closed rather than treating missing volume as zero distribution days.
2. **Stage 2:** close > SMA(50) > SMA(150) > SMA(200), SMA(200) rising over 20 sessions, close at least 30% above the trailing 252-session low and no more than 25% below its 252-session high, and six-month return above Nifty 50.
3. **Pullback / VCP:** green latest daily bar, close in the upper 40% of its range, volume no more than 90% of the *prior* 20-session average, low above the prior 10-session swing low, and close within 6% of SMA(50). A new-entry confirmation must be made from 3:00–3:25 PM IST.
4. **Risk / fees:** stop is 2–7% below entry; trailing gap is 1.5× ATR(14); target is at least 6.5% above entry and estimated net reward-to-risk is at least 2.5:1.

The scanner uses the trailing daily-bar API response and checks the confirmation clock. The 4:00 PM workflow is deliberately post-close only: Gate 3 is out of window, so it cannot produce a new entry alert. The 3:05 PM run is the scheduled confirmation run. A manual run outside the confirmation window also skips new entry checks. If both slots are occupied, the script returns before initializing Upstox or making market-data requests.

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

In Streamlit Community Cloud, deploy this repository with `app.py` as the entry point. Add the optional Upstox and Telegram credentials in **App settings → Secrets** (TOML). Without an Upstox token, daily OHLCV and backtesting continue through Yahoo Finance:

```toml
UPSTOX_ANALYTICS_TOKEN = "..."
UPSTOX_ACCESS_TOKEN = "..."
TELEGRAM_BOT_TOKEN = "..."
TELEGRAM_CHAT_ID = "..."
```

Upstox values are optional for historical data; the app tries Upstox first when a token and instrument key are available, falls back to Yahoo if that request fails, and uses Yahoo for 3/5-year history while overlaying available recent Upstox candles. A live Upstox quote refreshes the current daily bar during the 3:00–3:25 PM IST scan window. The Upstox token expires according to the broker's OAuth policy; refresh/replace it when required. For GitHub Actions, add `UPSTOX_ANALYTICS_TOKEN` (or `UPSTOX_ACCESS_TOKEN`) as a repository Actions secret; Telegram values `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` are optional. Without Telegram values, qualifying candidates are printed in the job log but not sent. Do not commit `.env` or `.streamlit/secrets.toml`.

The API client uses normal bearer-token OAuth requests and does not rely on a fixed outbound IP, so it can run from a changing Jio IP or GitHub-hosted runner. Configure only read scopes for the Upstox app. The bot does not call any order-write endpoint.

## Automatic backtesting data

Select an NSE symbol and a 3-, 5-, or 10-year daily history in the Backtester tab, then press **Fetch candles & run backtest**. No CSV or manual OHLCV download is needed. The Nifty 50 benchmark is fetched automatically from Upstox or Yahoo Finance (`^NSEI`); equity history uses Yahoo's `.NS` ticker and merges current Upstox candles when available. The backtester confirms signals on the daily bar and enters at the next session's open to avoid same-bar lookahead. When both stop and target fall within the same daily bar, it assumes the stop was hit first. Open positions are marked to market at the final close; the win rate and profit factor only use closed trades.

## Fee model and caveats

The estimate includes ₹20 brokerage per leg, 0.1% STT on both legs, 0.015% buy stamp duty, 0.00307% NSE transaction charges, 0.0001% SEBI turnover charges, 18% GST on brokerage/exchange/SEBI/DP charges, and one ₹20 CDSL delivery debit plus GST on sell. These are explicit assumptions, not a broker bill; update the constants in `core/costs.py` if the broker/exchange tariff changes. Slippage is separate and configurable in the backtest.

Price history and quotes are subject to Upstox/Yahoo availability, rate limits, and exchange holidays. Upstox Historical Candle V3 provides the recent official bars; Yahoo history extends multi-year backtests and can run without an Upstox token. The scheduled scan resolves current Nifty 100 constituents from the published NSE Indices file. If the Upstox instrument map is unavailable, the scan reports the warning and uses Yahoo's `.NS` symbols; if the constituent list itself is unavailable or materially incomplete, the scan fails visibly rather than silently scanning a partial universe.

## Validate

```powershell
python -m pytest -q
```

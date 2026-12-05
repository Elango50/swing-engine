"""Leak-free daily-bar delivery strategy backtest with estimated costs."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_ta_classic as ta

from core.costs import estimate_delivery_costs, minimum_target_for_rr, position_metrics
from core.data_loader import fetch_nifty100_symbols, fetch_yahoo_history_batch
from core.gates import normalize_ohlcv

BACKTEST_CACHE_PATH = Path(__file__).resolve().parents[1] / "data" / "backtest_cache.parquet"
BACKTEST_CACHE_TTL_SECONDS = 24 * 60 * 60
BACKTEST_CACHE_VERSION = 1
BACKTEST_YEARS = 5
NIFTY50_SYMBOL = "^NSEI"
MAX_OPEN_TRADES = 2
MAX_HOLD_TRADING_DAYS = 45
DEFAULT_SLIPPAGE_BPS = 10
OHLCV_COLUMNS = ("open", "high", "low", "close", "volume")
TRADE_COLUMNS = (
    "symbol",
    "entry_date",
    "exit_date",
    "entry_price",
    "exit_price",
    "quantity",
    "exit_reason",
    "bars_held",
    "fees",
    "net_pnl",
)


@dataclass(frozen=True)
class BacktestResult:
    trades: pd.DataFrame
    equity_curve: pd.Series
    win_rate: float
    profit_factor: float
    max_drawdown: float
    net_pnl: float
    closed_trades: int
    capital_base: float = 50_000.0

    def summary(self) -> dict[str, float | int]:
        return {
            "total_trades": self.closed_trades,
            "win_rate": self.win_rate,
            "profit_factor": self.profit_factor,
            "max_drawdown": self.max_drawdown,
            "net_pnl": self.net_pnl,
            "closed_trades": self.closed_trades,
        }

    def period_comparison(self) -> pd.DataFrame:
        rows: list[dict[str, float | int | str]] = []
        periods = (
            ("2021-2023", pd.Timestamp("2021-01-01"), pd.Timestamp("2023-12-31")),
            ("2024-2026", pd.Timestamp("2024-01-01"), pd.Timestamp("2026-12-31")),
        )
        for label, start, end in periods:
            if self.trades.empty:
                period_trades = self.trades
            else:
                exits = pd.to_datetime(self.trades["exit_date"])
                period_trades = self.trades.loc[(exits >= start) & (exits <= end)]
            pnls = period_trades["net_pnl"].astype(float).tolist() if not period_trades.empty else []
            wins = [pnl for pnl in pnls if pnl > 0]
            losses = [-pnl for pnl in pnls if pnl < 0]
            period_curve = self.equity_curve.loc[
                (self.equity_curve.index >= start) & (self.equity_curve.index <= end)
            ]
            period_drawdown = (
                float(((period_curve - period_curve.cummax()) / self.capital_base).min())
                if not period_curve.empty
                else 0.0
            )
            rows.append(
                {
                    "period": label,
                    "total_trades": len(pnls),
                    "win_rate": len(wins) / len(pnls) if pnls else 0.0,
                    "profit_factor": (
                        sum(wins) / sum(losses)
                        if losses
                        else (float("inf") if wins else 0.0)
                    ),
                    "net_pnl": sum(pnls),
                    "max_drawdown": period_drawdown,
                }
            )
        return pd.DataFrame(rows)

    def trade_diagnostics(self) -> dict[str, float | None]:
        if self.trades.empty:
            return {
                "average_winner_pct": None,
                "average_loser_pct": None,
                "average_holding_days": None,
                "total_fees": 0.0,
            }
        returns = self.trades["net_pnl"].astype(float) / (
            self.trades["entry_price"].astype(float) * self.trades["quantity"].astype(float)
        )
        winners = returns[returns > 0]
        losers = returns[returns < 0]
        return {
            "average_winner_pct": float(winners.mean() * 100) if not winners.empty else None,
            "average_loser_pct": float(losers.mean() * 100) if not losers.empty else None,
            "average_holding_days": float(self.trades["bars_held"].astype(float).mean()),
            "total_fees": float(self.trades["fees"].astype(float).sum()),
        }


@dataclass(frozen=True)
class BacktestData:
    stock_histories: dict[str, pd.DataFrame]
    market_history: pd.DataFrame
    requested_symbols: tuple[str, ...]
    missing_symbols: tuple[str, ...]
    cache_hit: bool


def _normalize_backtest_history(history: pd.DataFrame) -> pd.DataFrame:
    data = normalize_ohlcv(history)
    if not isinstance(data.index, pd.DatetimeIndex):
        raise ValueError("Backtest OHLCV history must use a DatetimeIndex.")
    if data.empty:
        raise ValueError("Backtest OHLCV history cannot be empty.")
    if data.index.tz is not None:
        data.index = data.index.tz_convert("Asia/Kolkata").tz_localize(None)
    return data.sort_index()


def _read_backtest_cache(path: Path) -> BacktestData | None:
    cached = pd.read_parquet(path)
    required = {"symbol", "date", "cache_metadata", *OHLCV_COLUMNS}
    if not required.issubset(cached.columns) or cached.empty:
        return None
    metadata_values = cached["cache_metadata"].dropna()
    if metadata_values.empty:
        return None
    try:
        metadata = json.loads(str(metadata_values.iloc[0]))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Backtest cache metadata is invalid: {path}.") from exc
    if (
        not isinstance(metadata, dict)
        or metadata.get("version") != BACKTEST_CACHE_VERSION
        or metadata.get("years") != BACKTEST_YEARS
        or metadata.get("auto_adjust") is not True
        or not isinstance(metadata.get("requested_symbols"), list)
    ):
        return None

    requested = tuple(
        str(symbol).strip().upper()
        for symbol in metadata["requested_symbols"]
        if str(symbol).strip()
    )
    if NIFTY50_SYMBOL not in requested:
        return None
    data = cached.loc[cached["symbol"].isin(requested)].copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    if data.empty or data["date"].isna().any():
        raise RuntimeError(f"Backtest cache contains invalid dates: {path}.")

    histories: dict[str, pd.DataFrame] = {}
    for symbol, group in data.groupby("symbol", sort=False):
        history = group.set_index("date").loc[:, list(OHLCV_COLUMNS)]
        histories[str(symbol)] = _normalize_backtest_history(history)
    market = histories.pop(NIFTY50_SYMBOL, None)
    if market is None:
        raise RuntimeError(f"Backtest cache does not contain Nifty 50 history: {path}.")
    stocks = {
        symbol: histories[symbol]
        for symbol in requested
        if symbol != NIFTY50_SYMBOL and symbol in histories
    }
    if not stocks:
        return None
    missing = tuple(
        symbol
        for symbol in requested
        if symbol != NIFTY50_SYMBOL and symbol not in stocks
    )
    return BacktestData(stocks, market, requested, missing, True)


def _write_backtest_cache(path: Path, histories: Mapping[str, pd.DataFrame], requested: tuple[str, ...]) -> None:
    rows: list[pd.DataFrame] = []
    for symbol, history in histories.items():
        frame = _normalize_backtest_history(history).rename_axis("date").reset_index()
        frame["symbol"] = symbol
        rows.append(frame.loc[:, ["symbol", "date", *OHLCV_COLUMNS]])
    if not rows:
        raise RuntimeError("Yahoo Finance returned no histories to cache.")
    cached = pd.concat(rows, ignore_index=True)
    cached["cache_metadata"] = None
    cached.loc[0, "cache_metadata"] = json.dumps(
        {
            "version": BACKTEST_CACHE_VERSION,
            "years": BACKTEST_YEARS,
            "auto_adjust": True,
            "requested_symbols": list(requested),
        }
    )
    temporary_path = path.with_name(f"{path.name}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        cached.to_parquet(temporary_path, index=False)
        temporary_path.replace(path)
    except (ImportError, OSError, ValueError) as exc:
        if temporary_path.exists():
            temporary_path.unlink(missing_ok=True)
        raise RuntimeError(f"Could not write the backtest cache at {path}: {type(exc).__name__}.") from exc


def load_nifty100_backtest_data(
    cache_path: str | Path | None = None,
    *,
    now: datetime | None = None,
) -> BacktestData:
    """Load adjusted five-year Nifty 100 and Nifty 50 data with a 24-hour Parquet cache."""
    path = Path(cache_path) if cache_path is not None else BACKTEST_CACHE_PATH
    current_time = now or datetime.now(timezone.utc)
    if current_time.tzinfo is None:
        current_time = current_time.replace(tzinfo=timezone.utc)
    if path.exists():
        cache_age = current_time.timestamp() - path.stat().st_mtime
        if 0 <= cache_age < BACKTEST_CACHE_TTL_SECONDS:
            try:
                cached_data = _read_backtest_cache(path)
            except (ImportError, OSError, ValueError) as exc:
                raise RuntimeError(f"Could not read the backtest cache at {path}: {type(exc).__name__}.") from exc
            if cached_data is not None:
                return cached_data

    symbols = fetch_nifty100_symbols()
    requested = tuple(
        dict.fromkeys(
            [*(symbol.strip().upper() for symbol in symbols if symbol.strip()), NIFTY50_SYMBOL]
        )
    )
    histories = fetch_yahoo_history_batch(
        list(requested),
        years=BACKTEST_YEARS,
        auto_adjust=True,
    )
    market = histories.get(NIFTY50_SYMBOL)
    if market is None:
        raise RuntimeError("Yahoo Finance did not return valid five-year Nifty 50 history.")
    market_history = _normalize_backtest_history(market)
    stock_histories = {
        symbol: _normalize_backtest_history(history)
        for symbol, history in histories.items()
        if symbol != NIFTY50_SYMBOL
    }
    if not stock_histories:
        raise RuntimeError("Yahoo Finance did not return any valid Nifty 100 equity histories.")
    missing = tuple(
        symbol
        for symbol in requested
        if symbol != NIFTY50_SYMBOL and symbol not in stock_histories
    )
    _write_backtest_cache(path, histories, requested)
    return BacktestData(stock_histories, market_history, requested, missing, False)


def _signals(
    stock: pd.DataFrame,
    market: pd.DataFrame,
    trade_capital: float,
    stop_loss_pct: float = 0.04,
) -> tuple[pd.Series, pd.Series]:
    close = stock["close"]
    sma50 = ta.sma(close, length=50)
    sma150 = ta.sma(close, length=150)
    sma200 = ta.sma(close, length=200)
    atr14 = ta.atr(stock["high"], stock["low"], close, length=14)
    if sma50 is None or sma150 is None or sma200 is None or atr14 is None:
        return pd.Series(False, index=stock.index), pd.Series(np.nan, index=stock.index)
    index = market.reindex(stock.index, method="ffill").dropna()
    index_close = index["close"].reindex(stock.index, method="ffill")
    index_volume = index["volume"].reindex(stock.index, method="ffill")
    index_sma50 = ta.sma(index_close, length=50)
    distribution = (index_close.pct_change() <= -0.002) & (index_volume > index_volume.shift(1))
    distribution_count = distribution.astype(int).rolling(25, min_periods=25).sum()

    prior_volume_average = stock["volume"].shift(1).rolling(20, min_periods=20).mean()
    prior_swing_low = stock["low"].shift(1).rolling(10, min_periods=10).min()
    day_range = (stock["high"] - stock["low"]).replace(0, np.nan)
    close_location = (close - stock["low"]) / day_range
    low_52w = stock["low"].rolling(252, min_periods=252).min()
    high_52w = stock["high"].rolling(252, min_periods=252).max()
    stock_return_6m = close.pct_change(126)
    market_return_6m = index_close.pct_change(126)

    volume_available = index_volume.gt(0).astype(int).rolling(26, min_periods=26).sum() >= 26
    gate1 = (index_close > index_sma50) & (distribution_count < 5) & volume_available
    gate2 = (
        (close > sma50)
        & (sma50 > sma150)
        & (sma150 > sma200)
        & (sma200 > sma200.shift(20))
        & (close >= 1.30 * low_52w)
        & (close >= 0.75 * high_52w)
        & (stock_return_6m > market_return_6m)
    )
    gate3 = (
        (close > stock["open"])
        & (close_location >= 0.60)
        & (prior_volume_average > 0)
        & (stock["volume"] > 0)
        & (stock["volume"] <= 0.90 * prior_volume_average)
        & (stock["low"] > prior_swing_low)
        & ((close / sma50 - 1).abs() <= 0.06)
    )
    gate4 = pd.Series(False, index=stock.index)
    candidates = (gate1 & gate2 & gate3).fillna(False)
    for day_date in candidates.index[candidates]:
        entry = float(close.loc[day_date])
        atr_value = float(atr14.loc[day_date])
        if not np.isfinite(atr_value) or atr_value <= 0:
            continue
        stop = entry * (1 - stop_loss_pct)
        target = max(entry * 1.085, minimum_target_for_rr(trade_capital, entry, stop))
        metrics = position_metrics(trade_capital, entry, stop, target)
        gate4.loc[day_date] = metrics["net_reward_to_risk"] >= 2.5
    return (gate1 & gate2 & gate3 & gate4).fillna(False).astype(bool), atr14


def run_backtest(
    stock_history: pd.DataFrame | Mapping[str, pd.DataFrame],
    nifty50_history: pd.DataFrame,
    *,
    trade_capital: float = 25_000,
    max_open_trades: int = MAX_OPEN_TRADES,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    stop_loss_pct: float = 0.04,
) -> BacktestResult:
    """Run a close-confirmed Nifty portfolio simulation with later-bar exits."""
    if trade_capital <= 0:
        raise ValueError("trade_capital must be positive.")
    if max_open_trades not in (1, MAX_OPEN_TRADES):
        raise ValueError(f"max_open_trades must be between 1 and {MAX_OPEN_TRADES}.")
    if not 0.02 <= stop_loss_pct <= 0.045:
        raise ValueError("stop_loss_pct must be between 2% and 4.5%.")
    if slippage_bps < 0:
        raise ValueError("slippage_bps cannot be negative.")
    if isinstance(stock_history, pd.DataFrame):
        raw_histories = {"STOCK": stock_history}
    elif isinstance(stock_history, Mapping) and stock_history:
        raw_histories = {
            str(symbol).strip().upper(): history
            for symbol, history in stock_history.items()
            if str(symbol).strip()
        }
    else:
        raise ValueError("At least one stock history is required.")
    if not raw_histories:
        raise ValueError("At least one stock history is required.")

    stocks = {
        symbol: _normalize_backtest_history(history)
        for symbol, history in raw_histories.items()
    }
    market = _normalize_backtest_history(nifty50_history)
    if NIFTY50_SYMBOL in stocks:
        raise ValueError("Pass Nifty 50 history separately from the equity histories.")

    atr_by_symbol: dict[str, pd.Series] = {}
    scheduled_entries: dict[pd.Timestamp, list[str]] = defaultdict(list)
    for symbol, stock in stocks.items():
        signal, atr14 = _signals(stock, market, trade_capital, stop_loss_pct)
        signal = signal.reindex(stock.index).fillna(False).astype(bool)
        atr_by_symbol[symbol] = atr14.reindex(stock.index)
        for signal_index in np.flatnonzero(signal.to_numpy()):
            if signal_index + 1 < len(stock.index):
                scheduled_entries[stock.index[signal_index]].append(symbol)

    calendar_dates = set(market.index)
    for stock in stocks.values():
        calendar_dates.update(stock.index)
    calendar = sorted(calendar_dates)
    if not calendar:
        raise ValueError("Backtest histories contain no trading dates.")

    slippage = slippage_bps / 10_000
    positions: dict[str, dict[str, object]] = {}
    completed: list[dict[str, object]] = []
    initial_equity = trade_capital * MAX_OPEN_TRADES
    daily_equity: list[tuple[pd.Timestamp, float]] = []
    realized_pnl = 0.0

    for day_date in calendar:
        for symbol, position in list(positions.items()):
            stock = stocks[symbol]
            if day_date <= position["entry_date"] or day_date not in stock.index:
                continue
            day = stock.loc[day_date]
            position["bars_held"] = int(position["bars_held"]) + 1
            position["last_close"] = float(day["close"])
            position["highest_price"] = max(float(position["highest_price"]), float(day["high"]))
            entry = float(position["entry"])
            stop = float(position["stop"])
            target = float(position["target"])
            quantity = int(position["quantity"])
            exit_price: float | None = None
            reason = ""
            if float(day["low"]) <= stop:
                exit_price = min(stop, float(day["open"])) * (1 - slippage)
                reason = "trailing stop" if bool(position["trailing_active"]) else "stop loss"
            elif float(day["high"]) >= target:
                exit_price = target * (1 - slippage)
                reason = "target"
            elif int(position["bars_held"]) >= MAX_HOLD_TRADING_DAYS:
                exit_price = float(day["close"]) * (1 - slippage)
                reason = "max holding period"

            if exit_price is not None:
                costs = estimate_delivery_costs(entry, exit_price, quantity)
                pnl = quantity * (exit_price - entry) - costs.total
                realized_pnl += pnl
                completed.append(
                    {
                        "symbol": symbol,
                        "entry_date": position["entry_date"],
                        "exit_date": day_date,
                        "entry_price": entry,
                        "exit_price": exit_price,
                        "quantity": quantity,
                        "exit_reason": reason,
                        "bars_held": int(position["bars_held"]),
                        "fees": costs.total,
                        "net_pnl": pnl,
                    }
                )
                del positions[symbol]
                continue

            atr14 = atr_by_symbol[symbol]
            atr_value = atr14.get(day_date, np.nan)
            if (
                float(position["highest_price"]) >= entry * 1.06
                and pd.notna(atr_value)
                and float(atr_value) > 0
            ):
                next_stop = max(stop, float(position["highest_price"]) - 2.0 * float(atr_value))
                position["stop"] = next_stop
                position["trailing_active"] = next_stop > float(position["initial_stop"])

        for symbol in sorted(scheduled_entries.get(day_date, [])):
            if len(positions) >= max_open_trades:
                break
            if symbol in positions:
                continue
            stock = stocks[symbol]
            if day_date not in stock.index:
                continue
            day = stock.loc[day_date]
            fill = float(day["close"]) * (1 + slippage)
            quantity = int(trade_capital // fill)
            if quantity <= 0:
                continue
            stop = fill * (1 - stop_loss_pct)
            target = max(fill * 1.085, minimum_target_for_rr(trade_capital, fill, stop))
            positions[symbol] = {
                "entry_date": day_date,
                "entry": fill,
                "quantity": quantity,
                "stop": stop,
                "initial_stop": stop,
                "target": target,
                "bars_held": 0,
                "last_close": float(day["close"]),
                "highest_price": fill,
                "trailing_active": False,
            }

        unrealized = 0.0
        for position in positions.values():
            mark = float(position["last_close"]) * (1 - slippage)
            quantity = int(position["quantity"])
            entry = float(position["entry"])
            charges = estimate_delivery_costs(entry, mark, quantity).total
            unrealized += quantity * (mark - entry) - charges
        daily_equity.append((day_date, initial_equity + realized_pnl + unrealized))

    last_date = calendar[-1]
    for symbol, position in list(positions.items()):
        entry = float(position["entry"])
        quantity = int(position["quantity"])
        exit_price = float(position["last_close"]) * (1 - slippage)
        costs = estimate_delivery_costs(entry, exit_price, quantity)
        pnl = quantity * (exit_price - entry) - costs.total
        realized_pnl += pnl
        completed.append(
            {
                "symbol": symbol,
                "entry_date": position["entry_date"],
                "exit_date": last_date,
                "entry_price": entry,
                "exit_price": exit_price,
                "quantity": quantity,
                "exit_reason": "end of data",
                "bars_held": int(position["bars_held"]),
                "fees": costs.total,
                "net_pnl": pnl,
            }
        )
    if daily_equity:
        daily_equity[-1] = (last_date, initial_equity + realized_pnl)

    equity = pd.Series(
        [value for _, value in daily_equity],
        index=pd.DatetimeIndex([day for day, _ in daily_equity]),
        name="equity",
    )
    drawdown = (equity - equity.cummax()) / initial_equity
    closed_pnls = [float(trade["net_pnl"]) for trade in completed]
    wins = [pnl for pnl in closed_pnls if pnl > 0]
    losses = [-pnl for pnl in closed_pnls if pnl < 0]
    profit_factor = sum(wins) / sum(losses) if losses else (float("inf") if wins else 0.0)
    net_pnl = float(equity.iloc[-1] - initial_equity)
    return BacktestResult(
        trades=pd.DataFrame(completed, columns=TRADE_COLUMNS),
        equity_curve=equity,
        win_rate=len(wins) / len(closed_pnls) if closed_pnls else 0.0,
        profit_factor=profit_factor,
        max_drawdown=float(drawdown.min()),
        net_pnl=net_pnl,
        closed_trades=len(completed),
        capital_base=initial_equity,
    )

"""Leak-free daily-bar delivery strategy backtest with estimated costs."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pandas_ta_classic as ta

from core.costs import estimate_delivery_costs, minimum_target_for_rr
from core.gates import normalize_ohlcv


@dataclass(frozen=True)
class BacktestResult:
    trades: pd.DataFrame
    equity_curve: pd.Series
    win_rate: float
    profit_factor: float
    max_drawdown: float
    net_pnl: float
    closed_trades: int

    def summary(self) -> dict[str, float | int]:
        return {
            "win_rate": self.win_rate,
            "profit_factor": self.profit_factor,
            "max_drawdown": self.max_drawdown,
            "net_pnl": self.net_pnl,
            "closed_trades": self.closed_trades,
        }


def _signals(stock: pd.DataFrame, market: pd.DataFrame, slot_capital: float) -> tuple[pd.Series, pd.Series]:
    close = stock["close"]
    sma50 = ta.sma(close, length=50)
    sma150 = ta.sma(close, length=150)
    sma200 = ta.sma(close, length=200)
    atr14 = ta.atr(stock["high"], stock["low"], close, length=14)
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
    proposed_stop = close * 0.96
    hurdle_target = pd.Series(
        [
            max(price * 1.065, minimum_target_for_rr(slot_capital, price, price * 0.96))
            for price in close
        ],
        index=close.index,
    )
    gate4 = (
        (atr14 > 0)
        & (hurdle_target >= close * 1.065)
        & (proposed_stop <= close * 0.98)
        & (proposed_stop >= close * 0.93)
    )
    return gate1 & gate2 & gate3 & gate4, atr14


def run_backtest(
    stock_history: pd.DataFrame,
    nifty50_history: pd.DataFrame,
    *,
    slot_capital: float = 25_000,
    slots: int = 2,
    slippage_bps: float = 5,
    stop_loss_pct: float = 0.04,
) -> BacktestResult:
    """Enter on next-session open after a signal; stops/targets use later OHLC bars."""
    if slot_capital <= 0 or slots <= 0:
        raise ValueError("slot_capital and slots must be positive.")
    if not 0.02 <= stop_loss_pct <= 0.07:
        raise ValueError("stop_loss_pct must be between 2% and 7%.")
    if slippage_bps < 0:
        raise ValueError("slippage_bps cannot be negative.")
    stock = normalize_ohlcv(stock_history)
    market = normalize_ohlcv(nifty50_history)
    signal, atr14 = _signals(stock, market, slot_capital)
    slippage = slippage_bps / 10_000
    positions: list[dict[str, object]] = []
    completed: list[dict[str, object]] = []
    daily_equity: list[tuple[pd.Timestamp, float]] = []
    realized_pnl = 0.0
    initial_equity = slot_capital * slots

    for index in range(1, len(stock)):
        day = stock.iloc[index]
        day_date = stock.index[index]
        if bool(signal.iloc[index - 1]) and len(positions) < slots:
            fill = float(day["open"]) * (1 + slippage)
            quantity = int(slot_capital // fill)
            if quantity > 0:
                stop = fill * (1 - stop_loss_pct)
                min_target = minimum_target_for_rr(slot_capital, fill, stop)
                target = max(fill * 1.065, min_target)
                positions.append(
                    {
                        "entry_date": day_date,
                        "entry": fill,
                        "quantity": quantity,
                        "stop": stop,
                        "target": target,
                    }
                )

        next_positions: list[dict[str, object]] = []
        for position in positions:
            entry = float(position["entry"])
            stop = float(position["stop"])
            target = float(position["target"])
            quantity = int(position["quantity"])
            exit_price: float | None = None
            reason = ""
            if float(day["low"]) <= stop:
                exit_price = min(stop, float(day["open"])) * (1 - slippage)
                reason = "stop loss / trailing stop"
            elif float(day["high"]) >= target:
                exit_price = target * (1 - slippage)
                reason = "target"

            if exit_price is not None:
                costs = estimate_delivery_costs(entry, exit_price, quantity)
                pnl = quantity * (exit_price - entry) - costs.total
                realized_pnl += pnl
                completed.append(
                    {
                        "entry_date": position["entry_date"],
                        "exit_date": day_date,
                        "entry_price": entry,
                        "exit_price": exit_price,
                        "quantity": quantity,
                        "exit_reason": reason,
                        "fees": costs.total,
                        "net_pnl": pnl,
                    }
                )
                continue

            updated = dict(position)
            if float(day["close"]) >= entry * 1.05 and pd.notna(atr14.iloc[index]):
                updated["stop"] = max(stop, float(day["close"]) - 1.5 * float(atr14.iloc[index]))
            next_positions.append(updated)
        positions = next_positions

        unrealized = 0.0
        for position in positions:
            mark = float(day["close"]) * (1 - slippage)
            quantity = int(position["quantity"])
            entry = float(position["entry"])
            charges = estimate_delivery_costs(entry, mark, quantity).total
            unrealized += quantity * (mark - entry) - charges
        daily_equity.append((day_date, initial_equity + realized_pnl + unrealized))

    last_date = stock.index[-1]
    if not daily_equity:
        daily_equity.append((last_date, initial_equity))
    equity = pd.Series(
        [value for _, value in daily_equity],
        index=pd.DatetimeIndex([day for day, _ in daily_equity]),
        name="equity",
    )
    drawdown = equity / equity.cummax() - 1
    closed_pnls = [float(trade["net_pnl"]) for trade in completed]
    wins = [pnl for pnl in closed_pnls if pnl > 0]
    losses = [-pnl for pnl in closed_pnls if pnl < 0]
    profit_factor = sum(wins) / sum(losses) if losses else (float("inf") if wins else 0.0)
    net_pnl = float(equity.iloc[-1] - initial_equity)
    return BacktestResult(
        trades=pd.DataFrame(completed),
        equity_curve=equity,
        win_rate=len(wins) / len(closed_pnls) if closed_pnls else 0.0,
        profit_factor=profit_factor,
        max_drawdown=float(drawdown.min()),
        net_pnl=net_pnl,
        closed_trades=len(completed),
    )

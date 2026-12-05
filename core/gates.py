"""Deterministic four-gate delivery swing strategy rules."""

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Literal
from zoneinfo import ZoneInfo

import pandas as pd
import pandas_ta_classic as ta

IST = ZoneInfo("Asia/Kolkata")
OHLCV_COLUMNS = ("open", "high", "low", "close", "volume")


@dataclass(frozen=True)
class GateResult:
    gate: int
    name: str
    passed: bool
    reasons: tuple[str, ...]
    metrics: dict[str, float | int | None] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ScanFunnel:
    loaded: int
    gate1_regime: Literal["PASS", "FAIL"]
    nifty50_close: float | None
    nifty50_sma50: float | None
    distribution_days_25: int | None
    gate2_stage2: int = 0
    gate3_pullback: int = 0
    gate4_rr_fees: int = 0


def normalize_ohlcv(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize OHLCV names and validate a daily, date-indexed history."""
    if frame.empty:
        raise ValueError("OHLCV history is empty.")
    data = frame.copy()
    data.columns = [str(column).strip().lower() for column in data.columns]
    missing = [column for column in OHLCV_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(f"OHLCV history is missing columns: {', '.join(missing)}")
    data = data.loc[:, list(OHLCV_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    data = data.dropna(subset=list(OHLCV_COLUMNS)).sort_index()
    data = data[~data.index.duplicated(keep="last")]
    if len(data) < 20:
        raise ValueError("At least 20 valid daily bars are required.")
    if (data[["open", "high", "low", "close"]] <= 0).any().any() or (data["volume"] < 0).any():
        raise ValueError("OHLC prices must be positive and volume cannot be negative.")
    return data


def distribution_days(index_history: pd.DataFrame, lookback: int = 25) -> int:
    """Count sessions down at least 0.2% on higher volume in the trailing window."""
    data = normalize_ohlcv(index_history)
    down = data["close"].pct_change() <= -0.002
    higher_volume = data["volume"] > data["volume"].shift(1)
    return int((down & higher_volume).tail(lookback).sum())


def evaluate_market_regime(
    index_history: pd.DataFrame,
    *,
    include_current_session: bool = False,
) -> GateResult:
    """Evaluate the Nifty 50 gate, failing closed when distribution volume is missing."""
    data = normalize_ohlcv(index_history)
    sma50 = ta.sma(data["close"], length=50)
    close = float(data["close"].iloc[-1])
    sma50_value = (
        float(sma50.iloc[-1])
        if sma50 is not None and pd.notna(sma50.iloc[-1])
        else None
    )
    reasons: list[str] = []
    if sma50_value is None or close <= sma50_value:
        reasons.append("Nifty 50 is not above its 50-DMA.")
    completed_sessions = data
    if not include_current_session and data.index[-1].date() == datetime.now(IST).date():
        completed_sessions = data.iloc[:-1]
    trailing_volume = completed_sessions["volume"].tail(26)
    if len(trailing_volume) < 26 or (trailing_volume <= 0).any():
        reasons.append("Nifty 50 volume is unavailable for a reliable distribution-day count.")
    count = distribution_days(completed_sessions)
    if count >= 5:
        reasons.append(f"{count} distribution days in the trailing 25 sessions (must be < 5).")
    return GateResult(
        1,
        "Nifty 50 regime",
        not reasons,
        tuple(reasons) or ("Regime checks passed.",),
        metrics={
            "nifty50_close": close,
            "nifty50_sma50": sma50_value,
            "distribution_days_25": count,
        },
    )


def atr_series(history: pd.DataFrame, length: int = 14) -> pd.Series:
    data = normalize_ohlcv(history)
    result = ta.atr(data["high"], data["low"], data["close"], length=length)
    if result is None:
        raise ValueError("Unable to calculate ATR(14) from the supplied history.")
    return result


def evaluate_gates(
    stock_history: pd.DataFrame,
    nifty50_history: pd.DataFrame,
    *,
    entry_price: float | None = None,
    stop_price: float | None = None,
    target_price: float | None = None,
    confirmed_at: datetime | None = None,
    require_confirmation_window: bool = True,
    include_current_session: bool = False,
    trade_capital: float = 25_000,
) -> list[GateResult]:
    """Evaluate gates using information available at the last daily close."""
    if trade_capital <= 0:
        raise ValueError("trade_capital must be positive.")
    stock = normalize_ohlcv(stock_history)
    market = normalize_ohlcv(nifty50_history)
    close = stock["close"]
    sma50 = ta.sma(close, length=50)
    sma150 = ta.sma(close, length=150)
    sma200 = ta.sma(close, length=200)
    atr14 = ta.atr(stock["high"], stock["low"], close, length=14)
    current_close = float(close.iloc[-1])

    def enough(series: pd.Series | None, position: int = -1) -> bool:
        return series is not None and pd.notna(series.iloc[position])

    gate1 = evaluate_market_regime(market, include_current_session=include_current_session)

    gate2_reasons: list[str] = []
    if not all(enough(series) for series in (sma50, sma150, sma200)):
        gate2_reasons.append("Insufficient history for the 50/150/200-DMA checks.")
        low_52w = float("nan")
        high_52w = float("nan")
    else:
        s50, s150, s200 = (float(series.iloc[-1]) for series in (sma50, sma150, sma200))
        if not current_close > s50 > s150 > s200:
            gate2_reasons.append("Trend stack must be Close > SMA(50) > SMA(150) > SMA(200).")
        if len(sma200.dropna()) < 21 or float(sma200.iloc[-1]) <= float(sma200.iloc[-21]):
            gate2_reasons.append("SMA(200) is not sloping upward over 20 sessions.")
        year_bars = stock.tail(252)
        if len(year_bars) < 252:
            gate2_reasons.append("Insufficient history for a complete 52-week range.")
        low_52w = float(year_bars["low"].min())
        high_52w = float(year_bars["high"].max())
        if current_close < 1.30 * low_52w:
            gate2_reasons.append("Close is less than 30% above the 52-week low.")
        if current_close < 0.75 * high_52w:
            gate2_reasons.append("Close is more than 25% below the 52-week high.")

    matching_market = market["close"].reindex(stock.index, method="ffill").dropna()
    stock_six_month = close.pct_change(126).iloc[-1] if len(close) > 126 else float("nan")
    market_six_month = matching_market.pct_change(126).iloc[-1] if len(matching_market) > 126 else float("nan")
    if pd.isna(stock_six_month) or pd.isna(market_six_month) or stock_six_month <= market_six_month:
        gate2_reasons.append("Six-month return does not beat Nifty 50 (or history is insufficient).")

    gate3_reasons: list[str] = []
    bar = stock.iloc[-1]
    bar_range = float(bar["high"] - bar["low"])
    close_location = (current_close - float(bar["low"])) / bar_range if bar_range > 0 else 0.0
    if current_close <= float(bar["open"]):
        gate3_reasons.append("Latest daily candle is not green.")
    if close_location < 0.60:
        gate3_reasons.append("Close is below the upper 40% of the daily range.")
    avg_volume = stock["volume"].shift(1).rolling(20).mean().iloc[-1]
    if (
        pd.isna(avg_volume)
        or float(avg_volume) <= 0
        or float(bar["volume"]) <= 0
        or float(bar["volume"]) > 0.90 * float(avg_volume)
    ):
        gate3_reasons.append("Pullback volume is above 90% of the prior 20-session average.")
    prior_swing_low = stock["low"].shift(1).rolling(10).min().iloc[-1]
    if pd.isna(prior_swing_low) or float(bar["low"]) <= float(prior_swing_low):
        gate3_reasons.append("Latest low is not above the prior 10-session swing low.")
    if not enough(sma50) or abs(current_close / float(sma50.iloc[-1]) - 1.0) > 0.06:
        gate3_reasons.append("Close is more than 6% from the 50-DMA.")
    if require_confirmation_window:
        confirmation = confirmed_at or datetime.now(IST)
        if confirmation.tzinfo is None:
            confirmation = confirmation.replace(tzinfo=IST)
        local_time = confirmation.astimezone(IST).time()
        if not (datetime.strptime("15:00", "%H:%M").time() <= local_time <= datetime.strptime("15:25", "%H:%M").time()):
            gate3_reasons.append("Confirmation is outside the 3:00–3:25 PM IST window.")

    gate4_reasons: list[str] = []
    price = float(entry_price if entry_price is not None else current_close)
    protective_stop = stop_price if stop_price is not None else price * 0.96
    objective = target_price if target_price is not None else price * 1.085
    if not 0.02 <= (price - protective_stop) / price <= 0.045:
        gate4_reasons.append("Stop-loss must be 2%–4.5% below entry.")
    if not enough(atr14) or float(atr14.iloc[-1]) <= 0:
        gate4_reasons.append("ATR(14) is unavailable for the 2.0x trailing gap.")
        trailing_gap = float("nan")
    else:
        trailing_gap = 2.0 * float(atr14.iloc[-1])
    if objective < price * 1.085:
        gate4_reasons.append("Target must be at least 8.5% above entry.")
    if price > 0 and protective_stop > 0 and objective > 0:
        from core.costs import minimum_target_for_rr, position_metrics

        if target_price is None:
            objective = max(objective, minimum_target_for_rr(trade_capital, price, protective_stop))
        metrics = position_metrics(trade_capital, price, protective_stop, objective)
        if metrics["net_reward_to_risk"] < 2.5:
            gate4_reasons.append("Fee-adjusted net reward-to-risk is below 2.5:1.")

    return [
        gate1,
        GateResult(2, "Stage 2 trend", not gate2_reasons, tuple(gate2_reasons) or ("Trend checks passed.",)),
        GateResult(3, "Pullback / VCP + confirmation", not gate3_reasons, tuple(gate3_reasons) or ("Pullback checks passed.",)),
        GateResult(
            4,
            "Risk, ATR trail & fee hurdle",
            not gate4_reasons,
            tuple(gate4_reasons)
            or (
                f"Risk checks passed; 2.0x ATR trailing gap is ₹{trailing_gap:.2f}, "
                "activated after a 6.0% favorable move.",
            ),
        ),
    ]

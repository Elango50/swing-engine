"""Estimated NSE delivery charges for cash-equity round trips."""

from dataclasses import asdict, dataclass
from math import floor


BROKERAGE_PER_ORDER = 20.0
STT_RATE = 0.001
STAMP_DUTY_RATE = 0.00015
NSE_TRANSACTION_RATE = 0.0000307
SEBI_TURNOVER_RATE = 0.000001
GST_RATE = 0.18
CDSL_DP_DEBIT = 18.59


@dataclass(frozen=True)
class DeliveryCosts:
    buy_brokerage: float
    sell_brokerage: float
    stt: float
    stamp_duty: float
    exchange_charges: float
    sebi_charges: float
    gst: float
    cdsl_dp_debit: float
    total: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def estimate_delivery_costs(entry_price: float, exit_price: float, quantity: int) -> DeliveryCosts:
    """Estimate both-leg delivery charges; ₹20 brokerage is charged per order."""
    if quantity <= 0 or entry_price <= 0 or exit_price <= 0:
        return DeliveryCosts(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    buy_value = entry_price * quantity
    sell_value = exit_price * quantity
    turnover = buy_value + sell_value
    buy_brokerage = BROKERAGE_PER_ORDER
    sell_brokerage = BROKERAGE_PER_ORDER
    stt = turnover * STT_RATE
    stamp_duty = buy_value * STAMP_DUTY_RATE
    exchange_charges = turnover * NSE_TRANSACTION_RATE
    sebi_charges = turnover * SEBI_TURNOVER_RATE
    cdsl_dp_debit = CDSL_DP_DEBIT
    gst = GST_RATE * (buy_brokerage + sell_brokerage + exchange_charges + sebi_charges + cdsl_dp_debit)
    values = (
        buy_brokerage,
        sell_brokerage,
        stt,
        stamp_duty,
        exchange_charges,
        sebi_charges,
        gst,
        cdsl_dp_debit,
    )
    return DeliveryCosts(*values, total=sum(values))


def position_metrics(
    trade_capital: float,
    entry_price: float,
    stop_price: float,
    target_price: float,
) -> dict[str, float | int]:
    """Return rounded-share allocation, estimated charges, risk and net reward/risk."""
    if trade_capital < 0 or entry_price <= 0 or stop_price <= 0 or target_price <= 0:
        raise ValueError("Capital and prices must be positive (capital may be zero).")

    quantity = floor(trade_capital / entry_price)
    allocated_cash = quantity * entry_price
    stop_costs = estimate_delivery_costs(entry_price, stop_price, quantity)
    target_costs = estimate_delivery_costs(entry_price, target_price, quantity)
    risk = max(0.0, allocated_cash - quantity * stop_price + stop_costs.total)
    net_reward = max(0.0, quantity * target_price - allocated_cash - target_costs.total)
    return {
        "quantity": quantity,
        "allocated_cash": allocated_cash,
        "unallocated_cash": trade_capital - allocated_cash,
        "stop_costs": stop_costs.total,
        "target_costs": target_costs.total,
        "stop_loss_risk": risk,
        "net_reward": net_reward,
        "net_reward_to_risk": net_reward / risk if risk > 0 else 0.0,
    }


def minimum_target_for_rr(
    trade_capital: float,
    entry_price: float,
    stop_price: float,
    minimum_rr: float = 2.5,
) -> float:
    """Find the smallest target whose estimated net reward meets the fee hurdle."""
    low, high = entry_price, entry_price * 4
    for _ in range(60):
        middle = (low + high) / 2
        metrics = position_metrics(trade_capital, entry_price, stop_price, middle)
        if metrics["net_reward_to_risk"] >= minimum_rr:
            high = middle
        else:
            low = middle
    return high

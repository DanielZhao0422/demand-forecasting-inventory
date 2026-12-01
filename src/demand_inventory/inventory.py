"""Independent normalized-quantity newsvendor and periodic-review accounting."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from demand_inventory.forecast_metrics import matched


def newsvendor(y: np.ndarray, order: np.ndarray, overage: float, shortage: float) -> dict:
    matched(y, order)
    if not all(np.isfinite(c) and c > 0 for c in (overage, shortage)):
        raise ValueError("Both penalties must be finite and positive")
    excess = np.maximum(order - y, 0)
    lost = np.maximum(y - order, 0)
    total = float(y.sum())
    return {
        "cases": y.size,
        "mean_loss": float(np.mean(overage * excess + shortage * lost)),
        "mean_excess": float(excess.mean()),
        "mean_lost": float(lost.mean()),
        "mean_order": float(order.mean()),
        "fill": float(np.minimum(order, y).sum() / total) if total else None,
        "service": float(np.mean(lost == 0)),
    }


@dataclass(frozen=True)
class Scenario:
    lead: int = 1
    review: int = 1
    holding: float = 1.0
    shortage: float = 4.0

    def __post_init__(self) -> None:
        if not isinstance(self.lead, int) or self.lead < 0:
            raise ValueError("Lead must be a nonnegative integer")
        if not isinstance(self.review, int) or self.review < 1:
            raise ValueError("Review must be a positive integer")
        if not all(np.isfinite(c) and c > 0 for c in (self.holding, self.shortage)):
            raise ValueError("Both penalties must be finite and positive")

    @property
    def protection(self) -> int:
        return self.lead + self.review


SCENARIOS = (Scenario(),) + tuple(
    Scenario(lead, review, 1, shortage)
    for lead, review, shortage in product((0, 2), (1, 3), (1, 2, 4))
)


@dataclass
class Ledger:
    opening: np.ndarray
    receipts: np.ndarray
    position: np.ndarray
    orders: np.ndarray
    fulfilled: np.ndarray
    lost: np.ndarray
    closing: np.ndarray
    terminal_pipeline: np.ndarray


def replay(
    demand: np.ndarray, plan: np.ndarray, initial: np.ndarray, scenario: Scenario, *,
    rule: str = "order_up_to", incoming: np.ndarray | None = None, runoff: int = 0,
) -> Ledger:
    """Consume origin-issued stock targets or constant order sizes on a fixed path.

    Each incoming column arrives on the matching indexed day. Terminal pipeline
    columns retain arrival order beginning on the day immediately after replay.
    """
    if demand.ndim != 2 or initial.shape != (len(demand),):
        raise ValueError("Expected series-by-day demand and one opening stock per series")
    if not 0 <= runoff <= demand.shape[1] or rule not in {"order_up_to", "constant"}:
        raise ValueError("Invalid order rule or runoff length")
    matched(demand, plan)
    matched(initial, initial)
    pairs, days = demand.shape
    slots = max(scenario.lead, 1)
    if incoming is not None:
        if incoming.ndim != 2 or incoming.shape[0] != pairs:
            raise ValueError("Expected series-by-arrival-day pipeline")
        if incoming.size:
            matched(incoming, incoming)
        slots = max(slots, incoming.shape[1] - days)
    pipeline = np.zeros((pairs, days + slots))
    if incoming is not None:
        pipeline[:, :incoming.shape[1]] = incoming
    opening, receipts, position, orders, fulfilled, lost, closing = (
        np.zeros((pairs, days)) for _ in range(7)
    )
    on_hand = initial.copy()
    outstanding = pipeline.sum(axis=1)
    for t in range(days):
        opening[:, t] = on_hand
        arrivals = pipeline[:, t]
        outstanding -= arrivals
        available = on_hand + arrivals
        ip = available + np.maximum(outstanding, 0)
        position[:, t] = ip
        if t % scenario.review == 0 and t < days - runoff:
            orders[:, t] = plan[:, t] if rule == "constant" else np.maximum(plan[:, t] - ip, 0)
        if scenario.lead == 0:
            receipts[:, t] = arrivals + orders[:, t]
            available = available + orders[:, t]
        else:
            receipts[:, t] = arrivals
            pipeline[:, t + scenario.lead] += orders[:, t]
            outstanding += orders[:, t]
        served = np.minimum(available, demand[:, t])
        fulfilled[:, t] = served
        lost[:, t] = demand[:, t] - served
        on_hand = available - served
        closing[:, t] = on_hand
    return Ledger(opening, receipts, position, orders, fulfilled, lost, closing, pipeline[:, days:])


def replay_scores(ledger: Ledger, scenario: Scenario, run_in: int) -> dict:
    _, days = ledger.lost.shape
    if not 0 <= run_in < days:
        raise ValueError("Run-in must leave at least one scored day")
    lost = ledger.lost[:, run_in:]
    held = ledger.closing[:, run_in:]
    filled = ledger.fulfilled[:, run_in:]
    demand = float(lost.sum() + filled.sum())
    cycle_start = (run_in + scenario.review - 1) // scenario.review * scenario.review
    n_cycles = (days - cycle_start) // scenario.review
    cycles = slice(cycle_start, cycle_start + n_cycles * scenario.review)
    cycle_loss = ledger.lost[:, cycles].reshape(-1, scenario.review).sum(axis=1)
    cycle_demand = cycle_loss + ledger.fulfilled[:, cycles].reshape(-1, scenario.review).sum(axis=1)
    positive = cycle_demand > 0
    holding_cost = float(held.sum() * scenario.holding)
    shortage_cost = float(lost.sum() * scenario.shortage)
    return {
        "cases": lost.size,
        "total_cost": holding_cost + shortage_cost,
        "mean_cost": (holding_cost + shortage_cost) / lost.size,
        "holding_cost": holding_cost,
        "shortage_cost": shortage_cost,
        "mean_closing": float(held.mean()),
        "mean_order": float(ledger.orders[:, run_in:].mean()),
        "mean_lost": float(lost.mean()),
        "fill": float(filled.sum() / demand) if demand else None,
        "cycles": cycle_loss.size,
        "cycle_service": float(np.mean(cycle_loss == 0)) if cycle_loss.size else None,
        "positive_demand_cycle_service": float(np.mean(cycle_loss[positive] == 0))
        if positive.any() else None,
        "terminal_stock": float(ledger.closing[:, -1].sum()),
        "terminal_pipeline": float(ledger.terminal_pipeline.sum()),
    }

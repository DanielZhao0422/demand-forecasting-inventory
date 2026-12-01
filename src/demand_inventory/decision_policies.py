"""Quantity policies that consume issued predictions and simulated inventory only."""

import numpy as np

from demand_inventory.inventory import Scenario, newsvendor, replay
from demand_inventory.probabilistic import check_levels, critical_fractile


def quantile_column(levels: np.ndarray, overage: float, shortage: float) -> int:
    check_levels(levels)
    tau = critical_fractile(overage, shortage)
    matches = np.flatnonzero(np.isclose(levels, tau, rtol=0, atol=1e-12))
    if len(matches) != 1:
        raise ValueError("The scenario fractile must have an exact registered quantile")
    return int(matches[0])


def issued_plans(point: dict, distributions: dict, levels: np.ndarray, buffer: float,
                 overage: float, shortage: float) -> dict[str, np.ndarray]:
    """Return target stocks without access to outcomes or replay state."""
    column = quantile_column(levels, overage, shortage)
    return issued_orders(point, {name: values[:, column] for name, values in distributions.items()},
                         buffer)


def issued_orders(point: dict, quantiles: dict, buffer: float) -> dict[str, np.ndarray]:
    if not np.isfinite(buffer) or buffer < 0:
        raise ValueError("A common buffer must be finite and nonnegative")
    orders = {f"unbuffered__{name}": values for name, values in point.items()}
    orders |= {f"buffered__{name}": values + buffer for name, values in point.items()}
    orders |= quantiles
    if any(not np.all(np.isfinite(q) & (q >= 0)) for q in orders.values()):
        raise ValueError("A required issued policy target is invalid")
    return orders


def forecast_replay(demand: np.ndarray, plan: np.ndarray, plan_horizon: int,
                    initial: np.ndarray, scenario: Scenario, *, constant: bool = False,
                    incoming: np.ndarray | None = None, runoff: int = 0):
    """The environment accepts an origin-aligned plan fixed independently of replay."""
    if plan_horizon != scenario.protection:
        raise ValueError("Issued protection period must equal lead plus review")
    return replay(demand, plan, initial, scenario, rule="constant" if constant else "order_up_to",
                  incoming=incoming, runoff=runoff)


def cost_details(y: np.ndarray, order: np.ndarray, overage: float, shortage: float) -> dict:
    scores = newsvendor(y, order, overage, shortage)
    return scores | {
        "total_loss": scores["mean_loss"] * scores["cases"],
        "mean_overage_penalty": scores["mean_excess"] * overage,
        "mean_underage_penalty": scores["mean_lost"] * shortage,
        "total_overage_penalty": scores["mean_excess"] * overage * scores["cases"],
        "total_underage_penalty": scores["mean_lost"] * shortage * scores["cases"],
    }


def paired_store_interval(delta: np.ndarray, store: np.ndarray, seed: int, draws: int) -> dict:
    """Conditional cluster bootstrap, holding fixed the observed dates and scenario."""
    if delta.shape != store.shape or not len(delta) or not np.isfinite(delta).all() or draws < 1:
        raise ValueError("Paired cluster inputs are invalid")
    groups, indexes = np.unique(store, return_inverse=True)
    sums = np.bincount(indexes, weights=delta)
    counts = np.bincount(indexes)
    rng = np.random.default_rng(seed)
    weight = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=draws)
    result = (weight @ sums) / (weight @ counts)
    return {
        "mean_delta": float(delta.mean()), "store_clusters": len(groups), "draws": draws,
        "descriptive_95_interval": np.quantile(result, [.025, .975]).tolist(),
    }

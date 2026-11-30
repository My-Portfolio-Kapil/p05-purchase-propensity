"""P5-07: action policy (nothing / nudge / discount) and its € simulation.

The policy picks, for each session, the action with the highest expected € given the model's
(calibrated) purchase probability p and the assumptions in config/assumptions.toml. Because the
expected value of each action is a smooth function of p, this splits the probability scale into bands.

Simulation on labelled sessions (y = did buy):
- y = 1 would have bought anyway: a discount costs discount × order value, a nudge costs nudge_cost.
- y = 0 didn't buy: a treated session converts with probability uplift(p) / (1 - p), where
  uplift(p) = peak uplift × 4p(1-p). The expected margin of those conversions counts as gain.
"""
import tomllib
from dataclasses import dataclass, fields

import numpy as np

from app.data import ROOT

CONFIG = ROOT / "config" / "assumptions.toml"
ACTIONS = ["nothing", "nudge", "discount"]


@dataclass
class Assumptions:
    avg_order_value: float
    margin: float
    discount: float
    nudge_cost: float
    nudge_uplift: float
    discount_uplift: float

    @classmethod
    def load(cls, path=CONFIG):
        raw = tomllib.loads(path.read_text())
        return cls(**{f.name: float(raw[f.name]) for f in fields(cls)})


def uplift(p, peak):
    return peak * 4 * p * (1 - p)


def expected_value(p, action, a):
    """Expected € of an action vs. doing nothing, for a session with purchase probability p."""
    p = np.asarray(p, dtype=float)
    if action == "nothing":
        return np.zeros_like(p)
    if action == "nudge":
        return uplift(p, a.nudge_uplift) * a.avg_order_value * a.margin - a.nudge_cost
    # Discount: margin on the extra buyers, minus the discount given to everyone who buys
    return (uplift(p, a.discount_uplift) * a.avg_order_value * (a.margin - a.discount)
            - p * a.avg_order_value * a.discount)


def choose(p, a):
    """Index into ACTIONS of the best action per session."""
    ev = np.stack([expected_value(p, act, a) for act in ACTIONS])
    return ev.argmax(axis=0)


def bands(a, step=0.001):
    """The policy as probability bands: [(action, from_p, to_p), ...]."""
    grid = np.arange(0, 1 + step / 2, step)
    best = choose(grid, a)
    out, start = [], 0
    for i in range(1, len(grid) + 1):
        if i == len(grid) or best[i] != best[start]:
            if i - 1 > start:  # skip single-point bands such as p = 0 exactly
                out.append((ACTIONS[best[start]], float(grid[start]), float(grid[i - 1])))
            start = i
    return out


def simulate(p, y, actions, a):
    """€ result of applying `actions` (ACTIONS indices) to sessions with probabilities p and outcomes y."""
    p, y, actions = np.asarray(p, float), np.asarray(y, int), np.asarray(actions)
    aov, m = a.avg_order_value, a.margin
    base = y * aov * m
    nudge, disc = actions == 1, actions == 2
    # Chance a non-buyer is converted: the uplift spread over the (1 - p) who weren't buying
    convert_n = np.where(y == 0, uplift(p, a.nudge_uplift) / np.clip(1 - p, 1e-9, None), 0)
    convert_d = np.where(y == 0, uplift(p, a.discount_uplift) / np.clip(1 - p, 1e-9, None), 0)
    profit = (base
              + nudge * (convert_n * aov * m - a.nudge_cost)
              + disc * (convert_d * aov * (m - a.discount) - y * aov * a.discount))
    extra_orders = nudge * convert_n + disc * convert_d
    return {
        "profit": float(profit.sum()),
        "orders": float(y.sum() + extra_orders.sum()),
        "discounts_given_to_buyers_anyway": float((disc * y).sum()),
        "shares": {act: float((actions == i).mean()) for i, act in enumerate(ACTIONS)},
    }


def compare(p, y, a):
    """Model policy vs. discount everyone vs. discount nobody, in € for the given sessions."""
    n = len(p)
    out = {
        "discount nobody": simulate(p, y, np.zeros(n, int), a),
        "discount everyone": simulate(p, y, np.full(n, 2), a),
        "model policy": simulate(p, y, choose(p, a), a),
    }
    nobody = out["discount nobody"]["profit"]
    for r in out.values():
        r["vs_nobody"] = r["profit"] - nobody
    return out

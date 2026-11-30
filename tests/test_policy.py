import dataclasses

import numpy as np
import pytest

from app.policy import ACTIONS, Assumptions, bands, choose, compare, expected_value, simulate

A = Assumptions(avg_order_value=100, margin=0.4, discount=0.1, nudge_cost=0.1, nudge_uplift=0.02,
                discount_uplift=0.10)


def test_defaults_load():
    a = Assumptions.load()
    assert 0 < a.discount < a.margin < 1


def test_doing_nothing_earns_margin_on_actual_buyers():
    r = simulate([0.2, 0.7, 0.1], [0, 1, 1], np.zeros(3, int), A)
    assert r["profit"] == pytest.approx(2 * 100 * 0.4)
    assert r["orders"] == 2


def test_discount_costs_buyers_and_converts_non_buyers():
    # Buyer: margin minus discount. Non-buyer at p=0.5: converts with 0.10 * 4 * 0.25 / 0.5 = 0.2
    r = simulate([0.5, 0.5], [1, 0], np.full(2, 2), A)
    assert r["profit"] == pytest.approx(100 * 0.3 + 0.2 * 100 * 0.3)
    assert r["discounts_given_to_buyers_anyway"] == 1


def test_expected_value_matches_simulation_on_average():
    # Over many sessions with outcome drawn from p, the simulation's € converges to the expected value
    rng = np.random.default_rng(0)
    p = np.full(200_000, 0.3)
    y = (rng.random(len(p)) < p).astype(int)
    for i, act in enumerate(ACTIONS):
        gain = simulate(p, y, np.full(len(p), i), A)["profit"] - simulate(p, y, np.zeros(len(p), int), A)["profit"]
        assert gain / len(p) == pytest.approx(float(expected_value([0.3], act, A)[0]), abs=0.05)


def test_no_discount_below_break_even():
    # Discount beats nothing only if 4 * uplift * (margin - discount) > discount
    below = dataclasses.replace(A, discount_uplift=0.1 / (4 * 0.3) - 0.001)
    above = dataclasses.replace(A, discount_uplift=0.1 / (4 * 0.3) + 0.01)
    assert "discount" not in [b[0] for b in bands(below)]
    assert "discount" in [b[0] for b in bands(above)]


def test_likely_buyers_never_get_a_discount():
    assert ACTIONS[choose([0.9], A)[0]] != "discount"


def test_bands_cover_the_scale_in_order():
    b = bands(A)
    assert b[0][1] <= 0.001 and b[-1][2] == pytest.approx(1.0)
    assert all(x[2] < y[1] for x, y in zip(b, b[1:]))


def test_policy_beats_both_baselines_in_expectation():
    rng = np.random.default_rng(1)
    p = rng.beta(1, 5, 50_000)
    y = (rng.random(len(p)) < p).astype(int)
    r = compare(p, y, A)
    assert r["model policy"]["profit"] >= r["discount nobody"]["profit"]
    assert r["model policy"]["profit"] >= r["discount everyone"]["profit"]

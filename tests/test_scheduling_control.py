"""Tests for the schedulers and the edge controller.

Author: Rajib Dash
"""

import numpy as np
import pytest

from semantic_pushpull.config import SimConfig
from semantic_pushpull.controller import baseline_controller, semantic_controller
from semantic_pushpull.schedulers import (MaxAoIUplink, PureETUplink, RandomUplink,
                                          RoundRobinUplink, SemanticUplink,
                                          downlink_priority, top_m)

CFG = SimConfig(n_plants=6, m_ul=2, m_dl=2)
ONES, OFF = np.ones(6), np.zeros(6, dtype=bool)


def winners(granted):
    return np.flatnonzero(granted).tolist()


def test_top_m_orders_by_priority_and_leaves_spare_slots_idle():
    priority = np.array([1.0, 9.0, 5.0, 7.0])
    assert winners(top_m(priority, np.array([True, False, True, True]), 2)) == [2, 3]
    assert winners(top_m(priority, np.array([True, False, False, False]), 3)) == [0]
    assert winners(top_m(priority, np.zeros(4, dtype=bool), 3)) == []


def test_downlink_boost_starts_at_threshold():
    boosted = downlink_priority(CFG, np.ones(3), np.array([9, 10, 20]))
    assert boosted.tolist() == [1, 11, 21]


def test_push_needs_innovation_above_threshold():
    policy = SemanticUplink(CFG, ONES, None)
    innovation = np.array([1.0, 1.1, 0, 3.0, 2.0, 0])
    assert winners(policy.grant(0, innovation, ONES, OFF)) == [3, 4]


def test_pull_competes_with_push_on_one_scale():
    policy = SemanticUplink(CFG, ONES, None)
    innovation = np.array([1.5, 2.5, 0, 0, 0, 0])
    pull = np.array([False, False, True, False, False, False])
    aoi = np.array([1, 1, 20, 90, 1, 1])          # pull priority 2.0 beats push 1.5
    assert winners(policy.grant(0, innovation, aoi, pull)) == [1, 2]


def test_pure_et_ignores_pull_flags():
    policy = PureETUplink(CFG, ONES, None)
    assert winners(policy.grant(0, np.zeros(6), ONES * 99, ~OFF)) == []


def test_round_robin_serves_all_plants_equally():
    policy = RoundRobinUplink(CFG, ONES, None)
    grants = [policy.grant(k, ONES, ONES, OFF) for k in range(3)]
    assert np.sum(grants, axis=0).tolist() == [1] * 6


def test_max_aoi_picks_oldest():
    policy = MaxAoIUplink(CFG, ONES, None)
    assert winners(policy.grant(0, ONES, np.array([1, 8, 3, 9, 2, 1]), OFF)) == [1, 3]


def test_random_is_uniform_and_fills_the_budget():
    policy = RandomUplink(CFG, ONES, np.random.default_rng(0))
    grants = np.array([policy.grant(k, ONES, ONES, OFF) for k in range(6000)])
    assert np.all(grants.sum(axis=1) == 2)
    np.testing.assert_allclose(grants.mean(axis=0), 1 / 3, atol=0.03)


def algorithm_one(cfg, K, x_hat, u, received, ser_eff, sinr, gamma_th, aoi_c, pull):
    """Plain transcription of the paper's Algorithm 1 for a single plant."""
    if received:
        u_star = float(K @ x_hat)
        return "A", True, abs(u_star - u) + 1.0, False
    if ser_eff / cfg.ser_th + cfg.lam * gamma_th / sinr >= 1:
        return "B", False, None, pull
    u_star = float(K @ x_hat)
    change = abs(u_star - u)
    return "C", change > abs(K[2]) * np.deg2rad(cfg.dtheta_base_deg), change, aoi_c >= cfg.tau_c


def test_vectorized_controller_matches_algorithm_one():
    rng, n = np.random.default_rng(3), 5000
    K = rng.normal(0, 30, (n, 4))
    x_hat = rng.normal(0, 0.01, (n, 4))
    u = np.sum(K * x_hat, axis=1) + rng.normal(0, 0.2, n)
    received = rng.random(n) < 0.3
    ser, sinr = rng.uniform(0, 80, n), rng.exponential(9.5, n)
    aoi, pull = rng.integers(1, 20, n), rng.random(n) < 0.5
    d = semantic_controller(CFG, K, x_hat, u, received, ser, sinr, 1.0, aoi, pull)
    for i in range(n):
        cond, queued, priority, flag = algorithm_one(
            CFG, K[i], x_hat[i], u[i], received[i], ser[i], sinr[i], 1.0, aoi[i], pull[i])
        assert (d.condition[i], d.queued[i], d.pull[i]) == (cond, queued, flag)
        if queued:
            assert d.priority[i] == pytest.approx(priority)
    assert set(d.condition) == {"A", "B", "C"}


def test_uniform_deadband_differs_from_gain_normalized():
    K = np.zeros((2, 4))
    K[:, 2] = [10.0, 90.0]
    base = np.deg2rad(0.3)
    args = (K, np.zeros((2, 4)), np.array([20 * base, 60 * base]), np.zeros(2, dtype=bool),
            np.zeros(2), np.full(2, 100.0), 1.0, np.ones(2), np.zeros(2, dtype=bool))
    assert semantic_controller(CFG, *args).queued.tolist() == [True, False]
    uniform = SimConfig(n_plants=2, gain_normalized=False)      # threshold 50 * base
    assert semantic_controller(uniform, *args).queued.tolist() == [False, True]


def test_baseline_commands_follow_measurements():
    received = np.array([True, False])
    u_star, queued = baseline_controller(np.ones((2, 4)), np.ones((2, 4)), received)
    assert u_star.tolist() == [4, 4]
    assert queued.tolist() == [True, False]

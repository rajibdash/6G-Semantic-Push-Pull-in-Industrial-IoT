"""Tests for the configuration, plant model and uplink channel.

Author: Rajib Dash
"""

import numpy as np
import pytest

from semantic_pushpull.channel import RayleighUplink, mean_sinr_for_outage
from semantic_pushpull.config import SimConfig
from semantic_pushpull.plant import PlantBank, continuous_model, discretize

CFG = SimConfig()


@pytest.fixture
def bank():
    return PlantBank(CFG, np.random.default_rng(0))


def test_configuration_matches_table_one():
    assert (CFG.n_plants, CFG.m_ul, CFG.m_dl, CFG.n_steps) == (30, 10, 10, 6000)
    assert (CFG.ser_th, CFG.lam, CFG.tau_c, CFG.tau_a, CFG.beta) == (50, 1, 10, 10, 10)
    assert CFG.dtheta_base_deg == 0.3


def test_classes_are_evenly_cycled(bank):
    assert np.bincount(bank.cls).tolist() == [10, 10, 10]
    assert bank.cls[:4].tolist() == [0, 1, 2, 0]


def test_discretization_agrees_with_fine_euler():
    a, b = continuous_model(CFG, 0.5)
    ad, bd = discretize(a, b, CFG.ts)
    x, n = np.array([0.1, -0.2, 0.05, 0.3]), 20000
    expected = ad @ x + bd[:, 0] * 2.0
    for _ in range(n):
        x = x + (a @ x + b[:, 0] * 2.0) * CFG.ts / n
    np.testing.assert_allclose(x, expected, atol=1e-6)


def test_open_loop_unstable_and_closed_loop_stable(bank):
    for i in range(3):
        a, b, k = bank.A[i], bank.B[i], bank.K[i]
        assert np.abs(np.linalg.eigvals(a)).max() > 1
        assert np.abs(np.linalg.eigvals(a + np.outer(b, k))).max() < 1


def test_shorter_pendulum_is_more_unstable(bank):
    radius = [np.abs(np.linalg.eigvals(bank.A[i])).max() for i in range(3)]
    assert radius[0] > radius[1] > radius[2]


def test_measurement_noise_has_configured_spread(bank):
    noise = np.concatenate([bank.measure() - bank.x for _ in range(1000)])
    np.testing.assert_allclose(noise.std(axis=0), CFG.v_std, rtol=0.03)


def test_outage_inversion_reproduces_paper_sinr():
    assert 10 * np.log10(mean_sinr_for_outage(0.10, 1.0)) == pytest.approx(9.77, abs=0.01)


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.1])
def test_invalid_outage_is_rejected(bad):
    with pytest.raises(ValueError):
        mean_sinr_for_outage(bad, 1.0)


@pytest.mark.parametrize("p_out", [0.05, 0.10, 0.50])
def test_simulated_outage_rate(p_out):
    channel = RayleighUplink(200_000, p_out, 0.0, np.random.default_rng(1))
    granted = np.ones(channel.n, dtype=bool)
    lost = 1 - channel.received(granted, channel.draw()).mean()
    assert lost == pytest.approx(p_out, abs=0.005)


def test_only_granted_packets_can_arrive():
    channel = RayleighUplink(4, 0.1, 0.0, np.random.default_rng(1))
    got = channel.received(np.array([True, True, False, False]), np.array([2.0, 0.5, 2.0, 0.5]))
    assert got.tolist() == [True, False, False, False]

"""Tests for the closed loop and the experiments.

Author: Rajib Dash
"""

from dataclasses import replace

import numpy as np
import pytest

from semantic_pushpull import METHODS, SimConfig, simulate
from semantic_pushpull.experiments import (ABLATIONS, P_OUT_SWEEP, PROPOSED, aggregate,
                                           run_jobs, sensitivity_cases, sweep_jobs, variant_jobs)

SHORT = SimConfig(t_sim=5.0)


@pytest.fixture(scope="module")
def runs():
    return {m: simulate(m, SHORT, seed=0) for m in METHODS}


@pytest.fixture(scope="module")
def long_runs():
    return {m: [simulate(m, SimConfig(t_sim=20.0), s).metrics for s in range(3)]
            for m in METHODS}


def mean(runs, metric):
    return np.mean([r[metric] for r in runs])


@pytest.mark.parametrize("method", METHODS)
def test_budgets_and_reception(runs, method):
    r = runs[method]
    assert r.ul_granted.sum(axis=1).max() <= SHORT.m_ul
    assert r.dl_granted.sum(axis=1).max() <= SHORT.m_dl
    assert not np.any(r.ul_received & ~r.ul_granted)


@pytest.mark.parametrize("method", METHODS)
def test_input_is_held_without_a_downlink_grant(runs, method):
    r = runs[method]
    held = ~r.dl_granted[1:]
    np.testing.assert_array_equal(r.u[1:][held], r.u[:-1][held])


@pytest.mark.parametrize("method", METHODS)
def test_all_loops_stay_bounded(long_runs, method):
    assert max(r["theta_max_deg"] for r in long_runs[method]) < 20


def test_same_seed_repeats_and_other_seed_differs():
    a, b, c = (simulate(PROPOSED, SHORT, s) for s in (4, 4, 5))
    np.testing.assert_array_equal(a.theta, b.theta)
    assert not np.array_equal(a.theta, c.theta)


def test_methods_share_initial_state(runs):
    first = [r.theta[0] for r in runs.values()]
    for other in first[1:]:
        np.testing.assert_array_equal(first[0], other)


def test_baselines_send_one_command_per_measurement(runs):
    for method in METHODS:
        if method != PROPOSED:
            np.testing.assert_array_equal(runs[method].dl_granted, runs[method].ul_received)


def test_condition_shares_sum_to_one(runs):
    r = runs[PROPOSED]
    assert sum(r.conditions.values()) == pytest.approx(1)
    assert r.conditions["A"] == pytest.approx(r.ul_received.mean())


def test_proposed_method_trades_uplink_for_accuracy(long_runs):
    ours, et, periodic = (long_runs[m] for m in (PROPOSED, "PureET", "Round-Robin"))
    assert mean(ours, "ul_rate") < mean(periodic, "ul_rate") / 2
    assert mean(ours, "theta_rms_deg") < mean(et, "theta_rms_deg")
    assert mean(ours, "u_energy") < mean(et, "u_energy")


def test_removing_pull_increases_error():
    cfg = SimConfig(t_sim=20.0)
    rows = aggregate(run_jobs(variant_jobs(cfg, ABLATIONS, range(3))), ("variant",))
    error = {r["variant"]: r["theta_rms_deg"] for r in rows}
    assert error["No controller pull"] > error["Full method"]


def test_worse_channel_shifts_decisions_to_silence():
    good, bad = (simulate(PROPOSED, replace(SHORT, p_out=p)).conditions["B"] for p in (0.05, 0.5))
    assert bad > good


def test_sweep_average_gives_paper_utilization():
    assert 100 * (1 - np.mean(P_OUT_SWEEP)) == pytest.approx(75.7, abs=0.05)


def test_parallel_and_serial_runs_agree():
    jobs = sweep_jobs(SimConfig(t_sim=1.0), [0], p_outs=(0.1,))
    assert run_jobs(jobs, workers=2) == run_jobs(jobs, workers=1)


def test_aggregate_takes_group_means():
    rows = [{"m": "a", "seed": 0, "v": 1.0}, {"m": "a", "seed": 1, "v": 3.0},
            {"m": "b", "seed": 0, "v": 5.0}]
    assert aggregate(rows, ("m",)) == [{"m": "a", "runs": 2, "v": 2.0},
                                       {"m": "b", "runs": 1, "v": 5.0}]


def test_sensitivity_cases_change_the_configuration():
    base = SimConfig()
    for name, changes in sensitivity_cases(base).items():
        assert (replace(base, **changes) == base) == (name == "Default")

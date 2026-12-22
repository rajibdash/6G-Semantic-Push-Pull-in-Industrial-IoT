"""Tests for the learned pull policy and its training script.

Author: Rajib Dash
"""

import json

import matplotlib.image as mpimg
import numpy as np
import pytest

import train_model
from semantic_pushpull import SimConfig, simulate
from semantic_pushpull.experiments import PROPOSED
from semantic_pushpull.learned import (ERROR_CAP_DEG, FEATURE_NAMES, AgeTable, ErrorModel,
                                       LearnedPull, command_error_deg, controller_features,
                                       regression_scores, train)

SHORT = SimConfig(t_sim=3.0)


class Constant:
    """Stands in for a trained model."""

    def __init__(self, value):
        self.value = value

    def predict(self, x):
        return np.full(len(x), self.value)


def test_gradients_match_finite_differences():
    rng = np.random.default_rng(0)
    model = ErrorModel((4, 5, 3, 1), rng)
    x, y = rng.normal(size=(20, 4)), rng.normal(size=20)
    model.fit_scaling(x, y)
    _, grads = model.loss_and_gradients(x, y)
    for p, g in zip(model.parameters, grads):
        for idx in np.ndindex(p.shape):
            old, h = p[idx], 1e-5
            p[idx] = old + h
            up, _ = model.loss_and_gradients(x, y)
            p[idx] = old - h
            down, _ = model.loss_and_gradients(x, y)
            p[idx] = old
            assert g[idx] == pytest.approx((up - down) / (2 * h), abs=1e-7)


def test_training_learns_a_nonlinear_function():
    rng = np.random.default_rng(1)
    x = rng.uniform(-1, 1, (6000, 3))
    y = 1 + x[:, 0] ** 2 + np.abs(x[:, 1])
    model, history = train(x[:5000], y[:5000], x[5000:], y[5000:], batch=256)
    assert regression_scores(y[5000:], model.predict(x[5000:]))["r2"] > 0.97
    best = min(h["val_loss"] for h in history)
    assert model.loss_and_gradients(x[5000:], y[5000:])[0] == pytest.approx(best)


def test_saved_model_predicts_the_same(tmp_path):
    rng = np.random.default_rng(2)
    model = ErrorModel((3, 4, 1), rng)
    x = rng.normal(size=(10, 3))
    model.fit_scaling(x, np.arange(10.0))
    model.save(tmp_path / "m.npz")
    np.testing.assert_array_equal(ErrorModel.load(tmp_path / "m.npz").predict(x),
                                  model.predict(x))


def test_command_error_by_hand():
    K = np.array([[0.0, 0.0, -20.0, 5.0]])
    x = np.array([[9.0, 9.0, np.deg2rad(2.0), 0.0]])
    assert command_error_deg(K, x, np.zeros((1, 4)))[0] == pytest.approx(2.0)
    assert command_error_deg(K, 10 * x, np.zeros((1, 4)))[0] == ERROR_CAP_DEG


def test_features_are_finite_and_named():
    n = 3
    x = controller_features(np.arange(n), np.ones((n, 4)), np.ones(n), np.full(n, 7),
                            np.zeros((n, 4)), np.zeros(n), np.zeros(n), np.zeros(n))
    assert x.shape == (n, len(FEATURE_NAMES))
    assert np.isfinite(x).all()
    np.testing.assert_array_equal(x[:, 7:], np.eye(3))


def test_age_table_returns_group_means():
    x = np.zeros((3, 10))
    x[:, 7] = 1
    x[:, 0] = np.log([1, 1, 5])
    assert AgeTable(x, np.array([1.0, 3.0, 8.0])).predict(x).tolist() == [2, 2, 8]


def test_recording_does_not_change_the_run():
    log = []
    recorded = simulate(PROPOSED, SHORT, 0, recorder=log)
    np.testing.assert_array_equal(recorded.theta, simulate(PROPOSED, SHORT, 0).theta)
    assert len(log) == SHORT.n_steps


def test_threshold_controls_pulls():
    quiet = simulate(PROPOSED, SHORT, 0, learned=LearnedPull(Constant(0.5), 1.0))
    eager = simulate(PROPOSED, SHORT, 0, learned=LearnedPull(Constant(2.0), 1.0))
    assert quiet.metrics["ul_tx"] < eager.metrics["ul_tx"]
    assert np.all(eager.ul_granted[1:].sum(axis=1) == SHORT.m_ul)
    assert eager.conditions["B"] == 0


def test_learned_policy_needs_the_proposed_method():
    with pytest.raises(ValueError):
        simulate("PureET", SHORT, 0, learned=LearnedPull(Constant(1.0), 1.0))


def test_splits_do_not_share_seeds(monkeypatch):
    seen = []

    class FakePool:
        def map(self, fn, jobs):
            seen.append({seed for _, seed, _ in jobs})
            return [(np.zeros((1, 10)), np.zeros(1)) for _ in jobs]

    for split, runs in (("train", 6), ("val", 2), ("test", 2)):
        train_model.dataset(FakePool(), SHORT, split, runs)
        train_model.dataset(FakePool(), SHORT, split, runs, Constant(1.0))
    everything = [s for group in seen for s in group]
    assert len(everything) == len(set(everything))
    assert max(everything) < train_model.TUNING_START


def test_threshold_choice_respects_uplink_budget():
    def row(policy, setting, rate, rms):
        return {"policy": policy, "setting": setting, "seed": 0, "ul_rate": rate,
                "theta_rms_deg": rms}
    rows = [row("Fixed rule", 10, 100, 1.0), row("Learned", 0.5, 150, 0.5),
            row("Learned", 1.0, 90, 0.7), row("Learned", 2.0, 50, 0.9)]
    assert train_model.choose_threshold(rows, SimConfig()) == 1.0


def test_training_script_end_to_end(tmp_path):
    model_path, out = tmp_path / "models" / "m.npz", tmp_path / "out"
    train_model.main(["--quick", "--workers", "2", "--out", str(out),
                      "--model", str(model_path)])
    model = ErrorModel.load(model_path)
    assert model.weights[0].shape[0] == len(FEATURE_NAMES)
    assert json.loads((out / "summary.json").read_text())["epochs"] <= 3
    for name in ("learning_curve", "calibration", "policy_tradeoff"):
        image = mpimg.imread(out / f"{name}.png")[:, :, :3]
        assert (image.min(axis=2) < 0.9).mean() > 0.01
    for name in ("history", "closed_loop"):
        assert (out / f"{name}.csv").stat().st_size > 0

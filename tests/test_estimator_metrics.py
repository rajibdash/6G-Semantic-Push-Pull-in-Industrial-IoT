"""Tests for AoI, the predictor, SER and the metrics.

Author: Rajib Dash
"""

import numpy as np
import pytest

from semantic_pushpull.config import SimConfig
from semantic_pushpull.estimator import Estimator, update_aoi
from semantic_pushpull.metrics import jain_index, summarize

CFG = SimConfig(n_plants=2)


def make_estimator():
    return Estimator(CFG, lambda x, u: 2 * x + u[:, None])


def test_aoi_resets_or_grows():
    assert update_aoi(np.array([5, 5]), np.array([True, False])).tolist() == [1, 6]


def test_correct_adopts_only_received_data():
    est = make_estimator()
    est.x_hat[:] = 1.0
    est.correct(np.full((2, 4), 3.0), np.array([True, False]))
    assert est.x_hat[0].tolist() == [3.0] * 4
    assert est.x_hat[1].tolist() == [1.0] * 4


def test_ser_value_by_hand():
    est = make_estimator()
    est.x_hat[0] = [3.0, 4.0, 0.0, 0.0]           # squared norm 25
    y = np.zeros((2, 4))
    y[0] = [3.0, 4.0, 0.5, 0.0]                   # squared error 0.25
    est.correct(y, np.array([True, False]))
    assert est.ser[0] == pytest.approx(100, rel=1e-4)
    assert est.ser[1] == 0


def test_effective_ser_decays_saturates_and_is_capped():
    est = make_estimator()
    est.ser[:] = 100.0
    values = [est.effective_ser(np.array([a, a]))[0] for a in (1, 10, 20, 500)]
    assert values == [100, 10, 5, 5]
    est.ser[:] = 1e9
    assert est.effective_ser(np.array([1, 1])).tolist() == [CFG.ser_max] * 2


def test_predict_uses_model_and_input():
    est = make_estimator()
    est.x_hat[:] = 1.0
    est.predict(np.array([0.0, 5.0]))
    assert est.x_hat[:, 0].tolist() == [2.0, 7.0]


def test_jain_limits():
    assert jain_index(np.array([4, 4, 4])) == pytest.approx(1)
    assert jain_index(np.array([9, 0, 0])) == pytest.approx(1 / 3)
    assert jain_index(np.zeros(3)) == 1


def test_summary_by_hand():
    theta = np.deg2rad(np.array([[3.0, 0.0], [0.0, -4.0]]))
    received = np.array([[True, False], [True, False]])
    downlink = np.array([[True, True], [True, False]])
    m = summarize(theta, np.full((2, 2), 2.0), received, downlink, ts=0.5, m_ul=2)
    assert m["theta_rms_deg"] == pytest.approx(2.5)
    assert m["theta_max_deg"] == pytest.approx(4)
    assert m["u_energy"] == pytest.approx(8)
    assert (m["ul_tx"], m["dl_tx"], m["ul_rate"], m["ul_util_pct"]) == (2, 3, 2, 50)
    assert m["jain_1s"] == pytest.approx(0.5)
    assert m["jcc_ul"] == pytest.approx(12.5)
    assert m["jcc_ul_dl"] == pytest.approx(31.25)

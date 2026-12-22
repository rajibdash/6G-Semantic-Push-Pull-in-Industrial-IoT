"""Edge controller logic: Algorithm 1, applied to all plants at once.

Author: Rajib Dash
"""

from typing import NamedTuple

import numpy as np

from .config import SimConfig


class ControlDecision(NamedTuple):
    u_star: np.ndarray      # candidate command
    queued: np.ndarray      # whether the command enters the downlink queue
    priority: np.ndarray    # base priority rho_base
    pull: np.ndarray        # updated pull flags pi
    condition: np.ndarray   # "A", "B" or "C" for each plant


def semantic_controller(cfg: SimConfig, K, x_hat, u, received, ser_eff, sinr,
                        gamma_th, aoi_c, pull) -> ControlDecision:
    u_star = np.sum(K * x_hat, axis=1)
    change = np.abs(u_star - u)

    # Uniformity score: is an update needed, and is it likely to get through?
    score = ser_eff / cfg.ser_th + cfg.lam * gamma_th / sinr
    cond_a = received
    cond_b = ~received & (score >= 1.0)
    cond_c = ~received & (score < 1.0)

    gain = np.abs(K[:, 2])
    if not cfg.gain_normalized:
        gain = np.full_like(gain, gain.mean())
    deadband = gain * np.deg2rad(cfg.dtheta_base_deg)
    queued = cond_a | (cond_c & (change > deadband))
    priority = change + np.where(cond_a, 1.0, 0.0)

    # A clears the flag, C sets it from the AoI, and B leaves it unchanged.
    pull = np.where(cond_a, False, np.where(cond_c, aoi_c >= cfg.tau_c, pull))
    condition = np.where(cond_a, "A", np.where(cond_b, "B", "C"))
    return ControlDecision(u_star, queued, priority, pull, condition)


def baseline_controller(K, x_hat, received):
    """Baselines send a command only when a measurement arrives."""
    return np.sum(K * x_hat, axis=1), received

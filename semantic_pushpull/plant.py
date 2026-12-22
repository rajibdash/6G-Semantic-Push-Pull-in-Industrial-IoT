"""Heterogeneous inverted pendulums on carts: Eqs. (1) and (2).

Author: Rajib Dash
"""

import numpy as np
from scipy.linalg import expm, solve_discrete_are

from .config import SimConfig


def continuous_model(cfg: SimConfig, length: float):
    """Frictionless cart with a point-mass pendulum, linearized upright."""
    M, m, g = cfg.cart_mass, cfg.pend_mass, cfg.gravity
    a = np.zeros((4, 4))
    a[0, 1] = a[2, 3] = 1.0
    a[1, 2] = -m * g / M
    a[3, 2] = (M + m) * g / (M * length)
    b = np.array([[0.0], [1.0 / M], [0.0], [-1.0 / (M * length)]])
    return a, b


def discretize(a, b, ts: float):
    """Exact zero-order-hold discretization."""
    n, m = b.shape
    block = np.zeros((n + m, n + m))
    block[:n, :n], block[:n, n:] = a, b
    phi = expm(block * ts)
    return phi[:n, :n], phi[:n, n:]


def lqr_gain(a, b, q, r):
    """Gain K for the law u = K x, so K = -dlqr(A, B, Q, R)."""
    p = solve_discrete_are(a, b, q, r)
    return -np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)


class PlantBank:
    """State of all N plants, updated together."""

    def __init__(self, cfg: SimConfig, rng: np.random.Generator):
        self.cfg, self.rng = cfg, rng
        # Plants cycle through the instability classes: 0, 1, 2, 0, 1, 2, ...
        self.cls = np.arange(cfg.n_plants) % len(cfg.lengths)
        q, r = np.diag(cfg.q_diag), np.array([[cfg.r]])
        models = []
        for length in cfg.lengths:
            a, b = discretize(*continuous_model(cfg, length), cfg.ts)
            models.append((a, b[:, 0], lqr_gain(a, b, q, r)[0]))
        self.A = np.stack([models[c][0] for c in self.cls])   # (N, 4, 4)
        self.B = np.stack([models[c][1] for c in self.cls])   # (N, 4)
        self.K = np.stack([models[c][2] for c in self.cls])   # (N, 4)
        self.x = np.zeros((cfg.n_plants, 4))
        self.x[:, 2] = rng.normal(0.0, np.deg2rad(cfg.theta0_std_deg), cfg.n_plants)

    def propagate(self, x, u):
        """Noise-free model step, also used by the controller's predictor."""
        return np.einsum("nij,nj->ni", self.A, x) + self.B * u[:, None]

    def measure(self):
        """Eq. (2): full state plus Gaussian noise."""
        return self.x + self.rng.normal(size=self.x.shape) * self.cfg.v_std

    def step(self, u):
        """Eq. (1): advance the true state by one slot."""
        noise = self.rng.normal(size=self.x.shape) * self.cfg.w_std
        self.x = self.propagate(self.x, u) + noise

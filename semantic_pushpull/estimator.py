"""AoI counters, state predictor and State-to-Error Ratio: Eqs. (6) to (10).

Author: Rajib Dash
"""

import numpy as np

from .config import SimConfig


def update_aoi(aoi, delivered):
    """Eqs. (6) and (7): reset to 1 on delivery, otherwise grow by 1."""
    return np.where(delivered, 1, aoi + 1)


class Estimator:
    """Controller-side view of every plant."""

    def __init__(self, cfg: SimConfig, propagate):
        self.cfg, self.propagate = cfg, propagate
        self.x_hat = np.zeros((cfg.n_plants, 4))   # x_hat(k|k-1), then x_hat(k|k)
        self.ser = np.zeros(cfg.n_plants)          # no confidence before first data

    def correct(self, y, received):
        """Eqs. (8a) and (9): compare with fresh data, then adopt it."""
        eps = self.cfg.epsilon
        num = np.sum(self.x_hat**2, axis=1) + eps
        den = np.sum((y - self.x_hat) ** 2, axis=1) + eps
        self.ser = np.where(received, num / den, self.ser)
        self.x_hat = np.where(received[:, None], y, self.x_hat)

    def effective_ser(self, aoi_c):
        """Eq. (10): last SER, decayed by the controller-side AoI."""
        return np.minimum(self.cfg.ser_max, self.ser / np.minimum(aoi_c, self.cfg.delta_decay))

    def predict(self, u):
        """Eq. (8b): propagate with the input actually applied."""
        self.x_hat = self.propagate(self.x_hat, u)

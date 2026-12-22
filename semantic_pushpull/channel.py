"""Uplink Rayleigh block fading with outage: Eq. (4).

Author: Rajib Dash
"""

import numpy as np


def mean_sinr_for_outage(p_out: float, gamma_th: float) -> float:
    """Invert P_out = 1 - exp(-gamma_th / gamma_bar)."""
    if not 0.0 < p_out < 1.0:
        raise ValueError("p_out must lie strictly between 0 and 1")
    return -gamma_th / np.log(1.0 - p_out)


class RayleighUplink:
    """Draws an independent SINR for every plant in every slot."""

    def __init__(self, n_plants, p_out, gamma_th_db, rng: np.random.Generator):
        self.n, self.rng = n_plants, rng
        self.gamma_th = 10.0 ** (gamma_th_db / 10.0)
        self.gamma_bar = mean_sinr_for_outage(p_out, self.gamma_th)

    def draw(self):
        """SINR = gamma_bar * |h|^2, where |h|^2 is Exp(1) under Rayleigh fading."""
        return self.gamma_bar * self.rng.exponential(size=self.n)

    def received(self, granted, sinr):
        """Granted packets survive when SINR reaches the decoding threshold."""
        return granted & (sinr >= self.gamma_th)

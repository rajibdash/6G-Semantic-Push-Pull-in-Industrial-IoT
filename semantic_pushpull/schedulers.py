"""Uplink policies and slot arbitration: Eqs. (3) and (13) to (16).

Author: Rajib Dash
"""

import numpy as np

from .config import SimConfig


def top_m(priority, queued, m):
    """Eq. (16): grant the m highest-priority queued plants.

    Each plant has one entry, so duplicates cannot occur. Spare slots stay idle.
    Ties go to the lower plant index.
    """
    granted = np.zeros(len(queued), dtype=bool)
    idx = np.flatnonzero(queued)
    order = np.argsort(-priority[idx], kind="stable")
    granted[idx[order[:m]]] = True
    return granted


def downlink_priority(cfg: SimConfig, base, aoi_a):
    """Eq. (15): boost commands whose actuator has gone stale."""
    return base + cfg.beta * (aoi_a >= cfg.tau_a) * aoi_a / cfg.tau_a


class SemanticUplink:
    """Proposed 6G SL: sensor pushes (13) and controller pulls (14)."""

    def __init__(self, cfg, delta_s, rng):
        self.cfg, self.delta_s = cfg, delta_s

    def grant(self, k, innovation, aoi_c, pull, pull_priority=None):
        push = innovation > self.delta_s
        if pull_priority is None:
            pull_priority = aoi_c / max(self.cfg.tau_c, 1)
        push_priority = np.where(push, innovation / self.delta_s, 0.0)
        pull_priority = np.where(pull, pull_priority, 0.0)
        return top_m(np.maximum(push_priority, pull_priority), push | pull, self.cfg.m_ul)


class PureETUplink:
    """Sensor pushes only."""

    def __init__(self, cfg, delta_s, rng):
        self.cfg, self.delta_s = cfg, delta_s

    def grant(self, k, innovation, aoi_c, pull):
        return top_m(innovation / self.delta_s, innovation > self.delta_s, self.cfg.m_ul)


class RoundRobinUplink:
    """Fixed cyclic order."""

    def __init__(self, cfg, delta_s, rng):
        self.cfg = cfg

    def grant(self, k, innovation, aoi_c, pull):
        n, m = self.cfg.n_plants, self.cfg.m_ul
        granted = np.zeros(n, dtype=bool)
        granted[(k * m + np.arange(min(m, n))) % n] = True
        return granted


class MaxAoIUplink:
    """Largest controller-side AoI first."""

    def __init__(self, cfg, delta_s, rng):
        self.cfg = cfg

    def grant(self, k, innovation, aoi_c, pull):
        return top_m(aoi_c, np.ones(len(aoi_c), dtype=bool), self.cfg.m_ul)


class RandomUplink:
    """Uniformly random plants."""

    def __init__(self, cfg, delta_s, rng):
        self.cfg, self.rng = cfg, rng

    def grant(self, k, innovation, aoi_c, pull):
        granted = np.zeros(self.cfg.n_plants, dtype=bool)
        size = min(self.cfg.m_ul, self.cfg.n_plants)
        granted[self.rng.choice(self.cfg.n_plants, size, replace=False)] = True
        return granted

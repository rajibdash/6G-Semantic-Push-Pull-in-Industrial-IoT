"""Evaluation metrics from Table I: Eqs. (11) and (12) and the derived costs.

Author: Rajib Dash
"""

import numpy as np


def jain_index(counts):
    """Jain fairness of per-plant counts: 1 is equal, 1/N is one plant only."""
    total = np.sum(counts)
    if total == 0:
        return 1.0
    return float(total**2 / (len(counts) * np.sum(np.square(counts, dtype=float))))


def summarize(theta, u, ul_received, dl_granted, ts, m_ul):
    """Reduce (steps, plants) histories to scalar metrics."""
    steps = len(theta)
    theta_deg = np.rad2deg(theta)
    rms = float(np.sqrt(np.mean(theta_deg**2)))
    ul, dl = int(ul_received.sum()), int(dl_granted.sum())
    window = int(round(1.0 / ts))
    starts = range(0, steps - window + 1, window)
    jain = [jain_index(ul_received[s:s + window].sum(axis=0)) for s in starts]
    return {
        "theta_rms_deg": rms,
        "theta_max_deg": float(np.abs(theta_deg).max()),
        "u_energy": float(np.sum(u**2) * ts),
        "ul_tx": ul,
        "dl_tx": dl,
        "ul_rate": ul / (steps * ts),
        "ul_util_pct": 100.0 * ul / (steps * m_ul),
        "jain_1s": float(np.mean(jain)) if jain else float("nan"),
        "jcc_ul": ul * rms**2,             # matches the paper's tabulated values
        "jcc_ul_dl": (ul + dl) * rms**2,   # matches the paper's written definition
    }

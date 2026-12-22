"""Monte Carlo experiments built from many independent simulations.

Author: Rajib Dash
"""

import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from .config import SimConfig
from .simulator import METHODS, simulate

PROPOSED = "Proposed (6G SL)"

# Averaging 1 - P_out over these values gives 75.7 % utilization, which is what
# the paper's Table I reports for the baselines. They also match Fig. 2's x-axis.
P_OUT_SWEEP = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50)

# Each variant removes one mechanism from the proposed method.
ABLATIONS = {
    "Full method": {},
    "No controller pull": {"tau_c": 10**9},
    "No SER-SINR silence": {"ser_th": 1e12, "lam": 0.0},
    "Uniform deadband": {"gain_normalized": False},
    "No deadband": {"dtheta_base_deg": 0.0},
}


def scaled(values, factor):
    return tuple(v * factor for v in values)


def sensitivity_cases(cfg: SimConfig):
    """Halve and double the main parameters that the paper does not specify."""
    cases = {"Default": {}}
    for factor in (0.5, 2.0):
        cases[f"Process noise x{factor:g}"] = {"w_std": scaled(cfg.w_std, factor)}
        cases[f"Measurement noise x{factor:g}"] = {"v_std": scaled(cfg.v_std, factor)}
        cases[f"Sensor threshold x{factor:g}"] = {"delta_s_deg": scaled(cfg.delta_s_deg, factor)}
        cases[f"SER decay limit x{factor:g}"] = {"delta_decay": int(cfg.delta_decay * factor)}
    return cases


def _run(job):
    labels, method, cfg, seed = job
    result = simulate(method, cfg, seed)
    shares = {f"share_{c}": v for c, v in result.conditions.items()}
    return {**labels, "seed": seed, **result.metrics, **shares}


def run_jobs(jobs, workers=1):
    """Run jobs in order; the results do not depend on the worker count."""
    if workers <= 1:
        return [_run(job) for job in jobs]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(_run, jobs))


def sweep_jobs(cfg, seeds, p_outs=P_OUT_SWEEP):
    return [({"method": m, "p_out": p}, m, replace(cfg, p_out=p), s)
            for m in METHODS for p in p_outs for s in seeds]


def variant_jobs(cfg, variants, seeds):
    return [({"variant": name}, PROPOSED, replace(cfg, **changes), s)
            for name, changes in variants.items() for s in seeds]


def aggregate(rows, keys):
    """Mean of every metric for each distinct combination of keys, in input order."""
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    out = []
    for group_key, members in groups.items():
        names = [n for n in members[0] if n not in keys and n != "seed"
                 and isinstance(members[0][n], (int, float))]
        means = {n: float(np.mean([m[n] for m in members])) for n in names}
        out.append({**dict(zip(keys, group_key)), "runs": len(members), **means})
    return out


def write_csv(path, rows):
    fields = list(dict.fromkeys(name for row in rows for name in row))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fields)
        writer.writeheader()
        writer.writerows(rows)

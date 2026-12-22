"""Run every experiment and write tables and figures.

    python run_simulation.py            # full run, as in the README
    python run_simulation.py --quick    # short check

Author: Rajib Dash
"""

import argparse
import os
from dataclasses import replace
from pathlib import Path

from semantic_pushpull import METHODS, SimConfig, simulate
from semantic_pushpull import plots
from semantic_pushpull.experiments import (ABLATIONS, PROPOSED, aggregate, run_jobs,
                                           sensitivity_cases, sweep_jobs, variant_jobs,
                                           write_csv)

COLUMNS = (("theta_rms_deg", "RMS deg", ".2f"), ("theta_max_deg", "max deg", ".2f"),
           ("u_energy", "energy", ".0f"), ("ul_util_pct", "UL %", ".1f"),
           ("ul_tx", "UL pkts", ".0f"), ("dl_tx", "DL pkts", ".0f"),
           ("jain_1s", "Jain", ".3f"), ("jcc_ul", "Jcc UL", ".0f"),
           ("jcc_ul_dl", "Jcc UL+DL", ".0f"))


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def print_table(title, rows, key):
    print(f"\n{title}")
    print(f"{'':24}" + "".join(f"{head:>11}" for _, head, _ in COLUMNS))
    for row in rows:
        print(f"{row[key]:24}" + "".join(f"{row[c]:>11{f}}" for c, _, f in COLUMNS))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=positive_int, default=5, help="runs per setting")
    parser.add_argument("--workers", type=positive_int,
                        default=max(1, (os.cpu_count() or 2) - 2), help="parallel processes")
    parser.add_argument("--out", type=Path, default=Path("results"), help="output folder")
    parser.add_argument("--quick", action="store_true", help="one seed, 5 s simulated time")
    args = parser.parse_args(argv)

    cfg = SimConfig(t_sim=5.0) if args.quick else SimConfig()
    seeds = range(1 if args.quick else args.seeds)
    args.out.mkdir(parents=True, exist_ok=True)

    sweep = sweep_jobs(cfg, seeds)
    ablation = variant_jobs(cfg, ABLATIONS, seeds)
    sensitivity = variant_jobs(cfg, sensitivity_cases(cfg), seeds)
    rows = run_jobs(sweep + ablation + sensitivity, args.workers)
    for row in rows:
        row["dl_rate"] = row["dl_tx"] / cfg.t_sim
    a, b = len(sweep), len(sweep) + len(ablation)

    points = aggregate(rows[:a], ("method", "p_out"))
    methods = aggregate(rows[:a], ("method",))
    ablations = aggregate(rows[a:b], ("variant",))
    sensitivities = aggregate(rows[b:], ("variant",))

    print_table("Methods, averaged over the outage sweep", methods, "method")
    print_table("Ablation at 10 % outage", ablations, "variant")
    print_table("Sensitivity of the proposed method at 10 % outage", sensitivities, "variant")

    for name, table in (("methods", methods), ("outage_sweep", points),
                        ("ablation", ablations), ("sensitivity", sensitivities)):
        write_csv(args.out / f"{name}.csv", table)

    trace_cfg = replace(cfg, t_sim=min(cfg.t_sim, 5.0))
    traces = {m: simulate(m, trace_cfg, seed=0) for m in (PROPOSED, "PureET")}
    plots.plot_tradeoff(points, args.out / "tradeoff.png")
    plots.plot_costs(methods, args.out / "costs.png")
    plots.plot_ablation(ablations, args.out / "ablation.png")
    plots.plot_conditions(points, args.out / "conditions.png")
    plots.plot_traces(traces, trace_cfg, args.out / "traces.png")
    print(f"\n{len(rows)} runs of {len(METHODS)} methods. Results written to {args.out}/")


if __name__ == "__main__":
    main()

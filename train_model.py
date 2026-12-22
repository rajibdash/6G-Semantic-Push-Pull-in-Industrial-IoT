"""Train the learned pull policy and compare it with the fixed rule.

    python train_model.py            # full training, as in the README
    python train_model.py --quick    # short check

Author: Rajib Dash
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from semantic_pushpull import SimConfig, plots, simulate
from semantic_pushpull.experiments import PROPOSED, aggregate, write_csv
from semantic_pushpull.learned import AgeTable, LearnedPull, regression_scores, train

# Whole runs are assigned to one split, so no run is shared between splits.
SPLIT_START = {"train": 1000, "val": 2000, "test": 3000}
TUNING_START, EVALUATION_START = 4000, 6000
TRAIN_OUTAGES = (0.05, 0.20, 0.40)
EVALUATION_OUTAGES = (0.10, 0.30)           # not used for training
AGE_LIMITS = (5, 10, 15, 20, 30, 50)        # slots, for the fixed rule
THRESHOLDS = (0.4, 0.6, 0.8, 1.0, 1.3, 1.7, 2.2)   # degrees, for the learned rule


def collect(job):
    """Record one run and keep a random 5 % of its samples."""
    cfg, seed, learned = job
    log = []
    simulate(PROPOSED, cfg, seed, learned=learned, recorder=log)
    x, y = (np.concatenate(part) for part in zip(*log))
    keep = np.random.default_rng(seed).random(len(y)) < 0.05
    return x[keep], y[keep]


def evaluate(job):
    labels, cfg, seed, learned = job
    return {**labels, "seed": seed, **simulate(PROPOSED, cfg, seed, learned=learned).metrics}


def dataset(pool, cfg, split, runs, learned=None):
    """Vary the pull rule and outage so that many measurement ages are seen."""
    behaviours = [(replace(cfg, tau_c=t), None) for t in (5, 10, 30, 100)]
    if learned is not None:
        behaviours = [(cfg, LearnedPull(learned, t)) for t in (0.5, 1.0, 2.0)]
    settings = [(replace(c, p_out=p), rule) for c, rule in behaviours for p in TRAIN_OUTAGES]
    first = SPLIT_START[split] + (500 if learned is not None else 0)
    jobs = [(c, first + i, rule)
            for i, (c, rule) in enumerate(s for s in settings for _ in range(runs))]
    parts = list(pool.map(collect, jobs))
    return tuple(np.concatenate(part) for part in zip(*parts))


def joined(a, b):
    return tuple(np.concatenate(pair) for pair in zip(a, b))


def policy_jobs(cfg, model, seeds, outages):
    jobs = []
    for p in outages:
        c = replace(cfg, p_out=p)
        for t in AGE_LIMITS:
            labels = {"policy": "Fixed rule", "setting": t, "p_out": p}
            jobs += [(labels, replace(c, tau_c=t), s, None) for s in seeds]
        for t in THRESHOLDS:
            labels = {"policy": "Learned", "setting": t, "p_out": p}
            jobs += [(labels, c, s, LearnedPull(model, t)) for s in seeds]
    return jobs


def choose_threshold(rows, cfg):
    """Lowest-error threshold that uses no more uplink than the default fixed rule."""
    means = aggregate(rows, ("policy", "setting"))
    budget = next(r["ul_rate"] for r in means
                  if r["policy"] == "Fixed rule" and r["setting"] == cfg.tau_c)
    learned = [r for r in means if r["policy"] == "Learned"]
    affordable = [r for r in learned if r["ul_rate"] <= budget]
    if not affordable:
        return min(learned, key=lambda r: r["ul_rate"])["setting"]
    return min(affordable, key=lambda r: r["theta_rms_deg"])["setting"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--out", type=Path, default=Path("results/training"))
    parser.add_argument("--model", type=Path, default=Path("models/pull_policy.npz"))
    parser.add_argument("--quick", action="store_true", help="tiny data set and few epochs")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.model.suffix != ".npz":
        parser.error("--model must end in .npz")
    args.out.mkdir(parents=True, exist_ok=True)
    args.model.parent.mkdir(parents=True, exist_ok=True)

    quick = args.quick
    cfg = SimConfig(t_sim=2.0 if quick else 10.0)
    eval_cfg = SimConfig(t_sim=2.0 if quick else 30.0)
    runs = {"train": 1, "val": 1, "test": 1} if quick else {"train": 6, "val": 2, "test": 2}
    seeds = 1 if quick else 5
    epochs = 3 if quick else 30

    with ProcessPoolExecutor(args.workers) as pool:
        # Round 1 learns from the fixed rule. Round 2 adds runs steered by that model,
        # because the learned policy visits states the fixed rule does not.
        print("Round 1: fixed-rule data")
        data = {s: dataset(pool, cfg, s, n) for s, n in runs.items()}
        draft, _ = train(*data["train"], *data["val"], epochs=epochs)
        print("Round 2: adding data from the learned policy")
        data = {s: joined(data[s], dataset(pool, cfg, s, n, draft)) for s, n in runs.items()}
        model, history = train(*data["train"], *data["val"], epochs=epochs)

        print("Closed-loop comparison")
        tuning = list(pool.map(evaluate, policy_jobs(
            eval_cfg, model, range(TUNING_START, TUNING_START + seeds), (0.10,))))
        threshold = choose_threshold(tuning, eval_cfg)
        rows = list(pool.map(evaluate, policy_jobs(
            eval_cfg, model, range(EVALUATION_START, EVALUATION_START + seeds),
            EVALUATION_OUTAGES)))

    x_test, y_test = data["test"]
    scores = {"Neural network": regression_scores(y_test, model.predict(x_test)),
              "Age table": regression_scores(y_test, AgeTable(*data["train"]).predict(x_test))}
    curves = aggregate(rows, ("policy", "setting", "p_out"))
    chosen = [r for r in curves if r["setting"] == (
        threshold if r["policy"] == "Learned" else eval_cfg.tau_c)]

    print("\nPrediction error on test runs")
    for name, s in scores.items():
        print(f"  {name:15} MAE {s['mae_deg']:.3f} deg  RMSE {s['rmse_deg']:.3f} deg"
              f"  R2 {s['r2']:.3f}")
    print(f"\nClosed loop on evaluation runs, threshold {threshold:g} deg")
    for r in sorted(chosen, key=lambda r: r["p_out"]):
        print(f"  outage {r['p_out']:.0%}  {r['policy']:10}  RMS {r['theta_rms_deg']:.3f} deg"
              f"  uplink {r['ul_rate']:.0f}/s  energy {r['u_energy']:.0f}")

    # Count the evaluation seeds on which the learned rule is better on both axes.
    wins = {}
    for p in EVALUATION_OUTAGES:
        by_policy = {name: {r["seed"]: r for r in rows if r["p_out"] == p
                            and r["policy"] == name and r["setting"] == setting}
                     for name, setting in (("Fixed rule", eval_cfg.tau_c),
                                           ("Learned", threshold))}
        wins[f"{p:.2f}"] = sum(
            new["ul_rate"] < by_policy["Fixed rule"][s]["ul_rate"]
            and new["theta_rms_deg"] < by_policy["Fixed rule"][s]["theta_rms_deg"]
            for s, new in by_policy["Learned"].items())
        print(f"  outage {p:.0%}: lower error and lower uplink on "
              f"{wins[f'{p:.2f}']} of {seeds} seeds")

    model.save(args.model)
    summary = {"samples": {s: len(d[1]) for s, d in data.items()}, "epochs": len(history),
               "threshold_deg": threshold, "prediction": scores,
               "seeds_better_on_both": wins, "evaluation_seeds": seeds}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n",
                                           encoding="utf-8")
    write_csv(args.out / "history.csv", history)
    write_csv(args.out / "closed_loop.csv", curves)
    plots.plot_learning_curve(history, args.out / "learning_curve.png")
    plots.plot_calibration(y_test, model.predict(x_test), args.out / "calibration.png")
    plots.plot_policy_tradeoff(curves, args.out / "policy_tradeoff.png")
    print(f"\nModel saved to {args.model}; results written to {args.out}/")


if __name__ == "__main__":
    main()

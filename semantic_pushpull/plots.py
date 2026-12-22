"""Static figures for the simulation results.

Author: Rajib Dash
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import LogLocator, NullLocator  # noqa: E402

from .config import SimConfig  # noqa: E402
from .experiments import PROPOSED  # noqa: E402

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
STYLE = {   # method: (color, marker)
    PROPOSED: ("#257de0", "o"),
    "PureET": ("#f47230", "s"),
    "Round-Robin": ("#00b894", "^"),
    "Max-AoI": ("#f2a600", "D"),
    "Random": ("#ee7fac", "*"),
}
CONDITION_STYLE = {
    "A": ("#257de0", "A: fresh measurement"),
    "B": ("#f47230", "B: silence"),
    "C": ("#00b894", "C: stale estimate"),
}
COST_PANELS = (
    ("theta_rms_deg", "RMS angle error (deg)", "{:.2f}"),
    ("u_energy", "Actuation energy (N²s)", "{:,.0f}"),
    ("ul_rate", "Uplink rate (packets/s)", "{:.0f}"),
    ("dl_rate", "Downlink rate (packets/s)", "{:.0f}"),
)


def _clean(ax, grid="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=MUTED, length=0)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, path):
    fig.savefig(path, dpi=160, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_tradeoff(points, path):
    """Tracking error against uplink rate, one point per outage probability."""
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for method, (color, marker) in STYLE.items():
        pts = [p for p in points if p["method"] == method]
        ax.plot([p["ul_rate"] for p in pts], [p["theta_rms_deg"] for p in pts],
                color=color, marker=marker, markersize=12 if marker == "*" else 8,
                markeredgecolor="white", linewidth=1.5, label=method)
    ax.set(xlim=(0, 1000), xlabel="Uplink rate (received packets/s)",
           ylabel="RMS angle error (deg, log scale)", yscale="log")
    ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter("{x:g}")
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_title("Tracking error against uplink rate, for outage from 5 % to 50 %",
                 loc="left", color=INK, fontsize=12)
    ax.legend(frameon=False, labelcolor=INK)
    _clean(ax, "both")
    _save(fig, path)


def _bar_panels(rows, key, colors, title, path):
    names = [r[key] for r in rows]
    fig, axes = plt.subplots(1, len(COST_PANELS), figsize=(13, 0.5 * len(rows) + 1.2),
                             sharey=True)
    for ax, (metric, label, fmt) in zip(axes, COST_PANELS):
        values = [r[metric] for r in rows]
        bars = ax.barh(names, values, height=0.6, color=colors)
        ax.bar_label(bars, [fmt.format(v) for v in values], padding=3, color=INK, fontsize=9)
        ax.set_xlim(0, max(values) * 1.3 or 1)
        ax.set_title(label, loc="left", color=INK, fontsize=10)
        ax.set_xticks([])
        _clean(ax, None)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="y", labelcolor=INK)
    axes[0].invert_yaxis()
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    _save(fig, path)


def plot_costs(rows, path):
    colors = [STYLE[r["method"]][0] for r in rows]
    _bar_panels(rows, "method", colors,
                "Cost per method, averaged over the outage sweep (lower is better)", path)


def plot_ablation(rows, path):
    colors = [STYLE[PROPOSED][0]] + ["#9dc8f7"] * (len(rows) - 1)
    _bar_panels(rows, "variant", colors,
                "Effect of removing one mechanism from the proposed method (lower is better)",
                path)


def plot_conditions(points, path):
    """How often each controller branch is taken as the channel degrades."""
    pts = [p for p in points if p["method"] == PROPOSED]
    labels = [f"{100 * p['p_out']:.0f} %" for p in pts]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bottom = np.zeros(len(pts))
    for c, (color, name) in CONDITION_STYLE.items():
        share = np.array([100 * p[f"share_{c}"] for p in pts])
        bars = ax.bar(labels, share, bottom=bottom, width=0.6, color=color, label=name,
                      edgecolor="white", linewidth=1.5)
        ax.bar_label(bars, [f"{s:.0f}" for s in share], label_type="center",
                     color=INK, fontsize=9)
        bottom += share
    ax.set(xlabel="Outage probability (mean SINR falls to the right)",
           ylabel="Share of controller decisions (%)", ylim=(0, 100))
    ax.set_title("Controller decisions of the proposed method", loc="left",
                 color=INK, fontsize=12, pad=30)
    ax.legend(frameon=False, ncols=3, loc="lower left", bbox_to_anchor=(0, 1.0),
              labelcolor=INK)
    _clean(ax)
    _save(fig, path)


def plot_traces(results, cfg: SimConfig, path, t_max=5.0):
    """Angle of one plant per class, with a tick for each received measurement."""
    steps = min(int(t_max / cfg.ts), cfg.n_steps)
    t = np.arange(steps) * cfg.ts
    fig, axes = plt.subplots(len(cfg.lengths), 1, figsize=(9, 7), sharex=True, sharey=True)
    peak = max(np.abs(np.rad2deg(r.theta[:steps, :len(cfg.lengths)])).max()
               for r in results.values())
    for i, (ax, length) in enumerate(zip(np.atleast_1d(axes), cfg.lengths)):
        for row, (method, result) in enumerate(results.items()):
            color = STYLE[method][0]
            ax.plot(t, np.rad2deg(result.theta[:steps, i]), color=color, linewidth=1.6,
                    label=method)
            hits = t[result.ul_received[:steps, i]]
            ax.plot(hits, np.full(len(hits), -peak * (1.25 + 0.2 * row)), "|",
                    color=color, markersize=7)
        ax.axhline(0, color=AXIS, linewidth=0.8, zorder=0)
        ax.set_ylim(-peak * 1.65, peak * 1.15)
        ax.set_ylabel("Angle (deg)")
        ax.set_title(f"Pendulum length {length:g} m", loc="left", color=INK, fontsize=10)
        _clean(ax)
    axes = np.atleast_1d(axes)
    axes[-1].set_xlabel("Time (s); ticks below the curves mark received measurements")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, frameon=False, ncols=len(names), loc="upper right",
               labelcolor=INK)
    fig.suptitle("Angle of one plant per class", x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    _save(fig, path)


def plot_learning_curve(history, path):
    """Loss per epoch on the training and validation runs."""
    fig, ax = plt.subplots(figsize=(7, 4))
    epochs = [h["epoch"] for h in history]
    for key, name, color in (("train_loss", "Training runs", "#257de0"),
                             ("val_loss", "Validation runs", "#f47230")):
        ax.plot(epochs, [h[key] for h in history], color=color, linewidth=2, label=name)
    ax.set(xlabel="Epoch", ylabel="Mean squared error (scaled)")
    ax.set_title("Training of the error model", loc="left", color=INK, fontsize=12)
    ax.legend(frameon=False, labelcolor=INK)
    _clean(ax)
    _save(fig, path)


def plot_calibration(actual, prediction, path, bins=20):
    """Mean actual error against mean predicted error, in equal-count bins."""
    groups = np.array_split(np.argsort(prediction), bins)
    x = [prediction[g].mean() for g in groups]
    y = [actual[g].mean() for g in groups]
    top = 1.05 * max(*x, *y)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, top], [0, top], color=AXIS, linewidth=1.2, label="Perfect calibration")
    ax.plot(x, y, "o", color="#257de0", markersize=8, markeredgecolor="white",
            label="Test runs, 20 equal groups")
    ax.set(xlim=(0, top), ylim=(0, top), xlabel="Mean predicted error (deg)",
           ylabel="Mean actual error (deg)")
    ax.set_title("Predicted against actual command error", loc="left", color=INK, fontsize=12)
    ax.legend(frameon=False, labelcolor=INK)
    _clean(ax, "both")
    _save(fig, path)


def plot_policy_tradeoff(rows, path):
    """Error against uplink rate for the fixed and learned pull rules."""
    outages = sorted({r["p_out"] for r in rows})
    fig, axes = plt.subplots(1, len(outages), figsize=(5.2 * len(outages), 4.3),
                             sharey=True, squeeze=False)
    for ax, p_out in zip(axes[0], outages):
        for policy, color, marker in (("Fixed rule", "#f47230", "s"),
                                      ("Learned", "#257de0", "o")):
            pts = sorted((r["ul_rate"], r["theta_rms_deg"]) for r in rows
                         if r["policy"] == policy and r["p_out"] == p_out)
            ax.plot(*zip(*pts), color=color, marker=marker, markersize=8,
                    markeredgecolor="white", linewidth=1.5, label=policy)
        ax.set_xlabel("Uplink rate (received packets/s)")
        ax.set_title(f"Outage {100 * p_out:.0f} %", loc="left", color=INK, fontsize=11)
        _clean(ax, "both")
    axes[0][0].set_ylabel("RMS angle error (deg)")
    axes[0][0].set_ylim(bottom=0)
    axes[0][0].legend(frameon=False, labelcolor=INK)
    fig.tight_layout()
    _save(fig, path)

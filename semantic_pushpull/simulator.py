"""Closed-loop simulation of one scheduling method.

Author: Rajib Dash
"""

from dataclasses import dataclass, replace

import numpy as np

from .channel import RayleighUplink
from .config import SimConfig
from .controller import baseline_controller, semantic_controller
from .estimator import Estimator, update_aoi
from .learned import LearnedPull, command_error_deg, controller_features
from .metrics import summarize
from .plant import PlantBank
from .schedulers import (MaxAoIUplink, PureETUplink, RandomUplink, RoundRobinUplink,
                         SemanticUplink, downlink_priority, top_m)

METHODS = {
    "Proposed (6G SL)": SemanticUplink,
    "PureET": PureETUplink,
    "Round-Robin": RoundRobinUplink,
    "Max-AoI": MaxAoIUplink,
    "Random": RandomUplink,
}


@dataclass
class RunResult:
    metrics: dict
    theta: np.ndarray          # true angle [rad], shape (steps, plants)
    u: np.ndarray              # applied input [N]
    ul_granted: np.ndarray
    ul_received: np.ndarray
    dl_granted: np.ndarray
    conditions: dict           # share of (plant, slot) pairs in A, B and C


def simulate(method: str, cfg: SimConfig = SimConfig(), seed: int = 0,
             learned: LearnedPull | None = None, recorder: list | None = None) -> RunResult:
    """Run one method. The same seed gives every method the same noise and fading.

    learned:  replaces the SER, SINR and AoI tests of the proposed method.
    recorder: collects (features, true command error) pairs for training.
    """
    plant_rng, channel_rng, policy_rng = (
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3))
    plants = PlantBank(cfg, plant_rng)
    channel = RayleighUplink(cfg.n_plants, cfg.p_out, cfg.gamma_th_db, channel_rng)
    est = Estimator(cfg, plants.propagate)
    delta_s = np.deg2rad(np.asarray(cfg.delta_s_deg))[plants.cls]
    uplink = METHODS[method](cfg, delta_s, policy_rng)
    semantic = method == "Proposed (6G SL)"
    if learned is not None:
        if not semantic:
            raise ValueError("a learned pull policy needs the proposed method")
        cfg_ctrl = replace(cfg, ser_th=np.inf, lam=0.0)   # Condition B never applies
    else:
        cfg_ctrl = cfg

    n, steps = cfg.n_plants, cfg.n_steps
    u = np.zeros(n)
    theta_last = np.zeros(n)               # last angle the sensor delivered
    aoi_c = np.ones(n, dtype=int)
    aoi_a = np.ones(n, dtype=int)
    pull = np.zeros(n, dtype=bool)
    pull_priority = {}                     # extra scheduler input of the learned policy

    theta_h, u_h = np.zeros((steps, n)), np.zeros((steps, n))
    granted_h, received_h, dl_h = (np.zeros((steps, n), dtype=bool) for _ in range(3))
    counts = dict.fromkeys("ABC", 0)

    for k in range(steps):
        # 1. Sensors measure; the uplink scheduler grants slots.
        y = plants.measure()
        sinr = channel.draw()
        innovation = np.abs(y[:, 2] - theta_last)
        granted = uplink.grant(k, innovation, aoi_c, pull, **pull_priority)

        # 2. Fading decides which granted packets arrive.
        received = channel.received(granted, sinr)
        theta_last = np.where(received, y[:, 2], theta_last)
        est.correct(y, received)
        aoi_c = update_aoi(aoi_c, received)

        # 3. The controller queues commands; the downlink scheduler grants slots.
        if semantic:
            d = semantic_controller(cfg_ctrl, plants.K, est.x_hat, u, received,
                                    est.effective_ser(aoi_c), sinr, channel.gamma_th,
                                    aoi_c, pull)
            u_star, queued, pull = d.u_star, d.queued, d.pull
            if learned is not None or recorder is not None:
                features = controller_features(plants.cls, plants.K, aoi_c, aoi_a, est.x_hat,
                                               theta_last, u, est.ser)
            if recorder is not None:
                recorder.append((features, command_error_deg(plants.K, plants.x, est.x_hat)))
            if learned is not None:
                priority = learned.priority(features)
                pull = ~received & (priority > 1.0)
                pull_priority = {"pull_priority": priority}
            dl = top_m(downlink_priority(cfg, d.priority, aoi_a), queued, cfg.m_dl)
            for c in counts:
                counts[c] += int(np.sum(d.condition == c))
        else:
            u_star, queued = baseline_controller(plants.K, est.x_hat, received)
            dl = top_m(np.abs(u_star - u), queued, cfg.m_dl)

        # 4. Granted actuators update; all others hold their previous input.
        u = np.where(dl, u_star, u)
        aoi_a = update_aoi(aoi_a, dl)

        theta_h[k], u_h[k] = plants.x[:, 2], u
        granted_h[k], received_h[k], dl_h[k] = granted, received, dl

        # 5. The plants and the controller's predictor move to the next slot.
        plants.step(u)
        est.predict(u)

    shares = {c: v / (steps * n) for c, v in counts.items()} if semantic else {}
    return RunResult(summarize(theta_h, u_h, received_h, dl_h, cfg.ts, cfg.m_ul),
                     theta_h, u_h, granted_h, received_h, dl_h, shares)

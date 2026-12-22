"""All simulation parameters.

Values under "From the paper" are taken from Table I and Section V. Values under
"Assumed" are not given in the paper; they are choices made for this simulation.

Author: Rajib Dash
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class SimConfig:
    # --- From the paper ---
    n_plants: int = 30
    ts: float = 0.01                      # sampling period [s]
    t_sim: float = 60.0                   # simulated time [s]
    m_ul: int = 10                        # uplink slots per step
    m_dl: int = 10                        # downlink slots per step
    lengths: tuple = (0.2, 0.5, 1.0)      # pendulum length per class [m]
    gamma_th_db: float = 0.0              # SINR decoding threshold [dB]
    p_out: float = 0.10                   # outage probability (mean SINR 9.77 dB)
    ser_th: float = 50.0
    lam: float = 1.0                      # weight of the SINR penalty
    tau_c: int = 10                       # controller AoI threshold [slots]
    tau_a: int = 10                       # actuator AoI threshold [slots]
    beta: float = 10.0                    # downlink staleness boost
    dtheta_base_deg: float = 0.3          # base angular deadband [deg]

    # --- Assumed: not given in the paper ---
    cart_mass: float = 1.0                # [kg]
    pend_mass: float = 0.1                # [kg]
    gravity: float = 9.81                 # [m/s^2]
    q_diag: tuple = (1.0, 1.0, 100.0, 10.0)   # LQR state weights
    r: float = 1.0                        # LQR input weight
    # Standard deviations for [position, velocity, angle, angular velocity]
    w_std: tuple = (1e-4, 1e-3, 5e-4, 1e-2)   # process noise, per step
    v_std: tuple = (1e-3, 2e-3, 1e-3, 5e-3)   # measurement noise
    theta0_std_deg: float = 2.0           # spread of the initial angle [deg]
    delta_s_deg: tuple = (1.0, 1.0, 1.0)  # sensor trigger threshold per class [deg]
    ser_max: float = 1e3
    delta_decay: int = 20                 # AoI at which the SER decay saturates
    epsilon: float = 1e-6

    # --- Ablation switch ---
    gain_normalized: bool = True          # False: same input deadband for all plants

    @property
    def n_steps(self) -> int:
        return int(round(self.t_sim / self.ts))

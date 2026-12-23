<h1 align="center">6G Semantic Push-Pull in Industrial-IoT</h1>

<p align="center">
  <b><mark>Goal-Oriented Communication and Control Co-Design via Semantic Push-Pull in Industrial IoT for 6G benefit.</mark></b>
</p>

## 1. Problem Context & Architectural Design Overview

### 1.1 Industrial IoT Control Communication Bottleneck
Emerging 6G Industrial IoT (IIoT) Wireless Networked Control Systems (WNCS) must stabilize $N$ spatially distributed (i.e., numerorus dynamically heterogeneous), 
open-loop unstable physical plants over tightly constrained shared wireless links ($M_{\text{UL}}, M_{\text{DL}} \ll N$). Conventional/Traditional schedulers fail to balance 
communication efficiency with closed-loop control stability i.e., Classical schedulers fail along opposite extremes::

* **Periodic & Age-of-Information (AoI) Schedulers (`Round-Robin`, `Max-AoI`):** Guarantee bounded staleness and minimal tracking error,
but saturate radio resources regardless of whether plants are near equilibrium or actively disturbed.

* **Pure Event-Triggered (`PureET`) Schedulers:** Suppress data transmissions during steady state using local sensor thresholds, but suffer
from **silent deterioration** — if unobserved drift, process noise, or uplink packet drops occur, the controller lacks corrective feedback,
leading to divergent estimation drift and massive remedial actuation spikes.

### 1.2 Four Pillars of the Proposed 6G Semantic Layer (6G SL)
Positioned between the application/control logic and the radio resource scheduler, 
the **6G Semantic Layer (6G SL)** orchestrates a semantic push-pull co-design via four mechanisms:

1. **Independent Duplex Arbitration:** Arbitrates uplink (UL) sensor/pull queues and downlink (DL) actuator command queues independently under orthogonal FDMA capacity budgets ($M_{\text{UL}}, M_{\text{DL}}$).
2. **SER–SINR Uniformity Principle:** Unifies control side predictive confidence—quantified via the **State-to-Error Ratio (SER)**—with communication-side link reliability (**Signal-Interference-to-Noise Ratio, SINR**) into a single interpretable transmission suppression rule.
3. **Gain-Normalized Actuation Deadband:** Scales controller actuation deadbands ($\Delta_i^u$) by individual plant LQR feedback gains ($|K_{i,3}|$) to neutralize physical heterogeneity across aggressive and sluggish plants.
4. **AoI-Driven Controller Pull Mechanism:** Eliminates silent deterioration in event-triggered loops by empowering the edge controller to solicit fresh measurements whenever controller-side AoI ($\Delta_i^{\text{c}}$) reaches threshold $\tau^{\text{c}}$.

---

### 1.3 Repository Structure and Reading Guide

**Repository and simulation code author:** Rajib Dash. The paper it is based on is credited in Section 1.5.

```text
6G-Semantic-Push-Pull-in-Industrial-IoT/
├── README.md                    # Design documentation (this file)
├── Semantic Push-Pull in Industrial IoT.pdf   # Source paper
├── run_simulation.py            # Runs all experiments, writes tables and figures
├── train_model.py               # Trains and evaluates the learned pull policy
├── requirements.txt             # Python dependencies
├── semantic_pushpull/           # Simulation package
│   ├── __init__.py
│   ├── config.py                # All parameters, split into "paper" and "assumed"
│   ├── plant.py                 # Pendulum model, LQR gains, noise
│   ├── channel.py               # Rayleigh fading and outage
│   ├── estimator.py             # AoI counters, predictor, SER
│   ├── controller.py            # Algorithm 1
│   ├── schedulers.py            # 6G SL arbitration and the four baselines
│   ├── simulator.py             # Closed loop that connects all blocks
│   ├── metrics.py               # Error, energy, traffic, fairness, joint cost
│   ├── experiments.py           # Outage sweep, ablation, sensitivity
│   ├── learned.py               # Neural network and learned pull rule
│   └── plots.py                 # Figures
├── models/pull_policy.npz       # Trained network
├── results/                     # Generated tables and figures
│   └── training/                # Training curves and learned-policy evaluation
├── tests/                       # Automated tests
├── figures/                     # Figures cropped from the paper
├── LICENSE
└── .gitignore
```

**Code guide**

| File | Main contents | Implements |
|---|---|---|
| `config.py` | `SimConfig` | Table in Section 5.1 plus assumed values |
| `plant.py` | `PlantBank`, `discretize`, `lqr_gain` | Eqs. (1), (2) |
| `channel.py` | `RayleighUplink`, `mean_sinr_for_outage` | Eq. (4) and the outage formula |
| `estimator.py` | `Estimator`, `update_aoi` | Eqs. (6) to (10) |
| `controller.py` | `semantic_controller`, `baseline_controller` | Algorithm 1 |
| `schedulers.py` | `SemanticUplink`, `PureETUplink`, `RoundRobinUplink`, `MaxAoIUplink`, `RandomUplink`, `top_m`, `downlink_priority` | Eqs. (3), (13) to (16) |
| `simulator.py` | `simulate`, `RunResult` | Order of operations within a slot |
| `metrics.py` | `summarize`, `jain_index` | Eqs. (11), (12) and Section 6.1 metrics |
| `experiments.py` | Job lists, parallel runner, averaging, CSV output | Section 7 |
| `learned.py` | `ErrorModel`, `LearnedPull`, `train` | Section 8 |
| `plots.py` | One function per figure | Figures in Sections 7 and 8 |

**Which code makes the decisions (the agents)**

| Agent | Decision | Code |
|---|---|---|
| Sensor | When to push a measurement | `SemanticUplink` in `schedulers.py` |
| 6G Semantic Layer | Who gets uplink and downlink slots | `top_m` and `downlink_priority` in `schedulers.py` |
| Edge controller, rule-based | What to command, when to stay silent, when to pull | `semantic_controller` in `controller.py` |
| Edge controller, learned | When to pull, from predicted error | `LearnedPull` in `learned.py` |

**Where to look**

| If you want to... | Go to |
|---|---|
| See the whole system at a glance | Section 1.4 |
| Model the plant and channel | Section 2 |
| Compute AoI, SER, and state estimates | Section 3 |
| Design the sensor, scheduler, or controller | Sections 4.1 to 4.3 |
| Split the design into blocks with inputs and outputs | Section 4.5 |
| Choose or tune parameters | Sections 5.1 and 5.5 |
| Compare against baseline schedulers | Section 6 (paper) and Section 7 (this code) |
| Run or change the simulation | Section 7 |
| Train the learned policy | Section 8 |

### 1.4 System Architecture

<p align="center">
  <img src="figures/fig1-architecture.png" alt="Controller, 6G Semantic Layer, wireless network and N plants, linked by measurements, pull requests and control actions" width="620">
</p>
<p align="center"><b>Fig. 1.</b> Semantic push-pull architecture. The 6G SL coordinates sensor-initiated push updates, controller-initiated pull requests, and downlink control actions over shared wireless resources.</p>

| Flow | Direction | Initiated by | Trigger |
|---|---|---|---|
| **Push** update $\mathbf{y}_i(k)$ | Uplink | Sensor | Local innovation exceeds $\delta_i^{\text{s}}$ |
| **Pull** request | Controller to sensor; the response uses an uplink slot | Controller | Estimate is stale: $\Delta_i^{\text{c}} \ge \tau^{\text{c}}$ |
| **Control action** $u_i(k)$ | Downlink | Controller | Fresh measurement, or command change exceeds the deadband |

### 1.5 Source Paper

This README summarizes the following paper, included in this repository as [Semantic Push-Pull in Industrial IoT.pdf](Semantic%20Push-Pull%20in%20Industrial%20IoT.pdf). All figures and reported results are the authors' work (© 2026 IEEE).

> "Goal-Oriented Communication and Control Co-Design via Semantic Push-Pull in Industrial IoT," accepted in *IEEE GLOBECOM 2026*. [arXiv:2609.21566](https://arxiv.org/abs/2609.21566)

---

## 2. System Model

### 2.1 Plant Dynamics

Each plant $i \in \lbrace 1,\dots,N\rbrace$ is an inverted pendulum on a cart, a standard open-loop unstable benchmark. Its state holds cart position, cart velocity, pendulum angle, and angular velocity:

```text
\mathbf{x}_i(k) = \begin{bmatrix} p_i(k) & \dot{p}_i(k) & \theta_i(k) & \dot{\theta}_i(k) \end{bmatrix}^\top
```

Linearizing around the upright equilibrium and applying a zero-order hold with sampling period $T_s$ gives the dynamics (1) and the full-state measurement (2):

```text
\mathbf{x}_i(k+1) = \mathbf{A}_i \mathbf{x}_i(k) + \mathbf{B}_i u_i(k) + \mathbf{w}_i(k) \tag{1}
```

```text
\mathbf{y}_i(k) = \mathbf{C}\,\mathbf{x}_i(k) + \mathbf{v}_i(k) \tag{2}
```

The process noise is $\mathbf{w}_i(k) \sim \mathcal{N}(\mathbf{0}, \mathbf{Q}_w)$, the measurement noise is $\mathbf{v}_i(k) \sim \mathcal{N}(\mathbf{0}, \mathbf{R}_v)$, and the full state is observed, so $\mathbf{C} = \mathbf{I}_4$.

The input $u_i(k)$ is the horizontal force on the cart. The feedback gain comes from a discrete-time LQR, $\mathbf{K}_i = -\text{dlqr}(\mathbf{A}_i, \mathbf{B}_i, \mathbf{Q}, \mathbf{R})$, weighted to prioritize angular stability.

### 2.2 Shared Wireless Network

In each slot, the scheduled sets are bounded by separate uplink and downlink budgets:

```text
|\mathcal{G}^{\text{UL}}(k)| \le M_{\text{UL}}, \qquad |\mathcal{G}^{\text{DL}}(k)| \le M_{\text{DL}} \tag{3}
```

**Uplink: Rayleigh block fading with outage.** The received SINR is $\gamma_i(k) = \bar{\gamma}\,|h_i(k)|^2$, and a packet is lost when it falls below the decoding threshold $\gamma_{\text{th}}$:

```text
P_{\text{out}} = \Pr[\gamma < \gamma_{\text{th}}] = 1 - \exp\left(-\gamma_{\text{th}} / \bar{\gamma}\right)
```

With success indicator $S_i(k) \in \lbrace 0,1\rbrace$, the received uplink set is

```text
\mathcal{R}^{\text{UL}}(k) = \{\, i \in \mathcal{G}^{\text{UL}}(k) : S_i(k) = 1 \,\} \tag{4}
```

**Downlink: capacity-limited but error-free.** The base station has more transmit power and antennas than the sensor nodes, so every granted command arrives:

```text
\mathcal{R}^{\text{DL}}(k) = \mathcal{G}^{\text{DL}}(k) \tag{5}
```

---

## 3. Semantic Metrics and Estimation

### 3.1 Two-Sided Age of Information

The controller-side AoI counts slots since the last received measurement and gates pull requests. The actuator-side AoI counts slots since the last delivered command and gates downlink priority boosts.

```text
\Delta_i^{\text{c}}(k+1) = \begin{cases} 1, & i \in \mathcal{R}^{\text{UL}}(k) \\ \Delta_i^{\text{c}}(k) + 1, & \text{otherwise} \end{cases} \tag{6}
```

```text
\Delta_i^{\text{a}}(k+1) = \begin{cases} 1, & i \in \mathcal{R}^{\text{DL}}(k) \\ \Delta_i^{\text{a}}(k) + 1, & \text{otherwise} \end{cases} \tag{7}
```

### 3.2 Controller-Side Predictor

The controller adopts a measurement when one arrives, keeps its prediction otherwise, and then propagates the estimate through the plant model:

```text
\hat{\mathbf{x}}_i(k|k) = \begin{cases} \mathbf{y}_i(k), & i \in \mathcal{R}^{\text{UL}}(k) \\ \hat{\mathbf{x}}_i(k|k-1), & \text{otherwise} \end{cases} \tag{8a}
```

```text
\hat{\mathbf{x}}_i(k+1|k) = \mathbf{A}_i \hat{\mathbf{x}}_i(k|k) + \mathbf{B}_i u_i(k) \tag{8b}
```

As $\Delta_i^{\text{c}}$ grows, noise and linearization error accumulate in the estimate. This is the drift that pull requests correct.

### 3.3 State-to-Error Ratio (SER)

SER compares the size of the predicted state $\hat{\mathbf{x}}_i^-(k) = \mathbf{A}_i \hat{\mathbf{x}}_i(k-1) + \mathbf{B}_i u_i(k-1)$ with its error against a fresh measurement:

```text
\text{SER}_i(k) = \frac{\|\hat{\mathbf{x}}_i^-(k)\|^2 + \epsilon}{\|\mathbf{y}_i(k) - \hat{\mathbf{x}}_i^-(k)\|^2 + \epsilon} \tag{9}
```

A high SER means the predictor can be trusted; a low SER means open-loop extrapolation is unsafe. The regularizer $\epsilon > 0$ keeps the ratio well defined near equilibrium. Between measurements, the last SER decays with age:

```text
\text{SER}_i^{\text{eff}}(k) = \min\left( \text{SER}_{\max},\; \frac{\text{SER}_i}{\min(\Delta_i^{\text{c}}(k),\, \Delta_{\text{decay}})} \right) \tag{10}
```

$\Delta_{\text{decay}}$ limits the decay during long outages, and $\text{SER} _ {\max}$ caps the ratio near equilibrium.

### 3.4 Performance Objective

The goal is to stabilize every plant while minimizing both the RMS angular deviation (control cost) and the number of successful uplink transmissions (communication cost):

```text
J_\theta^{\text{RMS}} = \sqrt{\frac{1}{KN} \sum_{k=0}^{K-1} \sum_{i=1}^{N} \theta_i^2(k)} \tag{11}
```

```text
J_{\text{tx}} = \sum_{k=0}^{K-1} \sum_{i=1}^{N} \mathbf{1}\{ i \in \mathcal{R}^{\text{UL}}(k) \} \tag{12}
```

---

## 4. Scheduling and Control Framework

The organizing principle is that a channel slot is worth spending only when the packet's content meaningfully changes the closed-loop outcome.

### 4.1 Sensor: Event-Triggered Push

Each sensor remembers its last successfully transmitted angle and computes the innovation $\eta_i^{\text{s}}(k) = |\theta_i(k) - \theta_i^{\text{last}}|$. It creates a measurement data unit (MDU) only when $\eta_i^{\text{s}}(k) > \delta_i^{\text{s}}$, where the threshold is tailored to the plant. The push priority is normalized across plant types:

```text
\rho_i^{\text{push}}(k) = \frac{\eta_i^{\text{s}}(k)}{\delta_i^{\text{s}}} \tag{13}
```

The test is purely local: the sensor needs no knowledge of the other plants, the channel, or the scheduler queue.

### 4.2 6G Semantic Layer: Duplex Arbitration

The 6G SL has three roles:

* **Event aggregation:** merges sensor pushes and controller pulls into one uplink priority queue.
* **Semantic prioritization:** ranks entries using AoI, innovation magnitude $\Vert \mathbf{y}_i(k) - \hat{\mathbf{x}}_i(k)\Vert$, and actuator staleness.
* **Duplex arbitration:** grants the top $M_{\text{UL}}$ uplink and top $M_{\text{DL}}$ downlink entries independently.

Pull priority rises with controller-side AoI:

```text
\rho_i^{\text{pull}}(k) = \frac{\Delta_i^{\text{c}}(k)}{\max(\tau^{\text{c}}, 1)} \tag{14}
```

Downlink priority starts from the size of the planned command change and gains a boost once the actuator is stale, with strength $\beta > 0$:

```text
\rho_i^{\text{DL}}(k) = \rho_i^{\text{base}}(k) + \beta\, \mathbf{1}\{\Delta_i^{\text{a}}(k) \ge \tau^{\text{a}}\}\, \frac{\Delta_i^{\text{a}}(k)}{\tau^{\text{a}}} \tag{15}
```

Both queues are sorted in descending priority and deduplicated, so a plant holds at most one slot per direction:

```text
\begin{aligned}
\mathcal{G}^{\text{UL}}(k) &= \text{TopM}\left(\tilde{\mathcal{Q}}^{\text{UL}}(k),\; M_{\text{UL}}\right) \\
\mathcal{G}^{\text{DL}}(k) &= \text{TopM}\left(\tilde{\mathcal{Q}}^{\text{DL}}(k),\; M_{\text{DL}}\right)
\end{aligned} \tag{16}
```

Unused uplink slots stay idle on purpose. Plants without a downlink grant keep their previous input.

### 4.3 Edge Controller: Three Conditions

Each plant falls into exactly one branch per slot. Without a fresh measurement, the choice depends on the SER–SINR uniformity score:

```text
U_i(k) = \frac{\text{SER}_i^{\text{eff}}(k)}{\text{SER}_{\text{th}}} + \lambda \frac{\gamma_{\text{th}}}{\gamma_i^{\text{UL}}(k)}
```

```mermaid
flowchart TD
    S["Slot k, plant i"] --> R{"Fresh uplink<br/>measurement received?"}
    R -- Yes --> A["Condition A: fresh measurement<br/>Sync estimate, compute command,<br/>queue with high priority, clear pull flag"]
    R -- No --> U{"Uniformity score<br/>U ≥ 1?"}
    U -- Yes --> B["Condition B: silence<br/>No action queued"]
    U -- No --> C["Condition C: stale estimate<br/>Compute command from prediction"]
    C --> D{"Command change<br/>exceeds deadband?"}
    D -- Yes --> Q["Queue control action"]
    D -- No --> X["Discard command"]
    Q --> P{"Controller AoI ≥ τᶜ?"}
    X --> P
    P -- Yes --> PR["Raise pull flag"]
    P -- No --> PC["Lower pull flag"]
```

* **Condition A (fresh measurement):** the predictor synchronizes and a new command is queued with high priority.
* **Condition B (channel-aware silence):** a high SER means new information is not *needed*. A low SINR inflates the score because the packet is unlikely to be *delivered*. A high SINR does not force a transmission; it only removes the penalty.
* **Condition C (stale estimate):** the command is tested against the gain-normalized deadband $\Delta_i^u = |K_{i,3}| \cdot \Delta\theta_{\text{base}}$, and a pull is raised if the estimate is too old.

**Algorithm 1: per-slot edge controller logic for plant $i$**

```text
Inputs     R_UL(k), y_i(k), x_hat_i(k), u_i(k), AoI_c_i(k), SER_eff_i(k), SINR_i(k)
Constants  SER_th, gamma_th, lambda, tau_c, dtheta_base

if i in R_UL(k):                                      # Condition A: fresh measurement
    x_hat_i   = y_i(k)
    u_star_i  = K_i * x_hat_i
    priority  = |u_star_i - u_i| + 1.0
    queue control action with priority
    pull_i    = 0
else:
    U_i = SER_eff_i / SER_th + lambda * gamma_th / SINR_i
    if U_i >= 1:                                      # Condition B: silence
        queue nothing
    else:                                             # Condition C: stale estimate
        u_star_i  = K_i * x_hat_i
        deadband  = |K_i[3]| * dtheta_base
        if |u_star_i - u_i| > deadband:
            queue control action with priority |u_star_i - u_i|
        pull_i    = 1 if AoI_c_i >= tau_c else 0
```

### 4.4 Algorithm 1 Step by Step

| Step | What it does | Why |
|---|---|---|
| Check $i \in \mathcal{R}^{\text{UL}}(k)$ | Tests whether a measurement was received, not just scheduled | A granted packet can still be lost to fading |
| **A:** replace the estimate with $\mathbf{y}_i(k)$ | Resets accumulated prediction error | The measurement is more reliable than extrapolation |
| **A:** compute $u_i^\star = \mathbf{K}_i \hat{\mathbf{x}}_i$ | Applies the LQR law | Produces the candidate command |
| **A:** set priority to the command change plus 1.0 | Ranks the command in the downlink queue | The offset favors commands based on fresh data |
| **A:** set $\pi_i = 0$ | Clears the pull flag | The requested data has arrived |
| Compute $U_i$ | Adds normalized SER to the SINR penalty | Tests need and deliverability together |
| **B:** $U_i \ge 1$, so queue nothing | Stays silent; the actuator holds its last input | The prediction is trusted or the link is poor |
| **C:** compute $u_i^\star$ from the prediction | Applies the LQR law without new data | Keeps controlling between measurements |
| **C:** compare the change with $\Delta_i^u$ | Drops negligible commands | Saves downlink slots, scaled fairly across plants |
| **C:** set $\pi_i$ from $\Delta_i^{\text{c}} \ge \tau^{\text{c}}$ | Requests a measurement if data is too old | Prevents silent deterioration |

Two details matter when implementing this:

* Condition B does not change $\pi_i$, so a pull flag raised earlier stays raised.
* The deadband applies only in Condition C. Commands based on fresh measurements are always queued.

### 4.5 Design Blocks and Interfaces

This breakdown is derived from the paper's equations. Section 1.3 lists the file that implements each block.

| Block | Runs at | Inputs | Outputs | Key parameters | Equations |
|---|---|---|---|---|---|
| Plant model | Physical process | Applied input, disturbance | State | $T_s$, $L$, $\mathbf{Q}_w$ | (1) |
| Sensor trigger | Sensor | Current and last sent angle | Push MDU and priority | $\delta_i^{\text{s}}$ | (2), (13) |
| Uplink arbiter | 6G SL | Push MDUs, pull flags, AoI | Uplink grants | $M_{\text{UL}}$, $\tau^{\text{c}}$ | (3), (14), (16) |
| Uplink channel | Wireless network | Uplink grants, SINR | Received set | $\bar{\gamma}$, $\gamma_{\text{th}}$ | (4) |
| Predictor and SER | Edge controller | Measurements, applied input | State estimate, effective SER | $\epsilon$, $\text{SER} _ {\max}$, $\Delta_{\text{decay}}$ | (8a), (8b), (9), (10) |
| Control logic | Edge controller | Estimate, SER, SINR, AoI | Commands, pull flags | $\text{SER} _ {\text{th}}$, $\lambda$, $\tau^{\text{c}}$, $\Delta\theta_{\text{base}}$ | Algorithm 1 |
| Downlink arbiter | 6G SL | Queued commands, actuator AoI | Downlink grants | $M_{\text{DL}}$, $\tau^{\text{a}}$, $\beta$ | (5), (15), (16) |
| AoI counters | 6G SL / controller | Received sets | Both AoI values | – | (6), (7) |

**Signal flow within the loop**

```mermaid
flowchart LR
    P["Plant"] --> T["Sensor trigger"]
    T -- "push" --> UA["Uplink arbiter"]
    UA --> CH["Uplink channel<br/>Rayleigh fading"]
    CH --> E["Predictor and SER"]
    E --> C["Control logic<br/>Conditions A, B, C"]
    C -- "pull flag" --> UA
    C -- "command" --> DA["Downlink arbiter"]
    DA --> ACT["Actuator"]
    ACT --> P
```

---

## 5. Simulation Setup

### 5.1 Configuration

| Parameter | Symbol | Value |
|---|---|---|
| Number of plants | $N$ | 30 |
| Sampling period | $T_s$ | 10 ms |
| Simulated time | $T_{\text{sim}}$ | 60 s (6000 slots) |
| Uplink / downlink budget | $M_{\text{UL}} = M_{\text{DL}}$ | 10 resource blocks each |
| Contention ratio | $N : M_{\text{UL}}$ | 3 : 1 |
| Uplink channel | – | Rayleigh block fading |
| Downlink channel | – | Error-free, capacity-limited |
| Mean SINR | $\bar{\gamma}$ | 9.77 dB |
| SINR decoding threshold | $\gamma_{\text{th}}$ | 0 dB |
| Outage probability range | $P_{\text{out}}$ | 0.05 to 0.50 |
| SER threshold | $\text{SER} _ {\text{th}}$ | 50 |
| SINR penalty weight | $\lambda$ | 1.0 |
| AoI thresholds | $\tau^{\text{c}} = \tau^{\text{a}}$ | 10 slots |
| Downlink boost strength | $\beta$ | 10 |
| Base angular deadband | $\Delta\theta_{\text{base}}$ | 0.3° |

### 5.2 Plant Classes

The 30 plants are cycled evenly across three classes, giving 10 plants each.

| Class | Pendulum length $L$ |
|---|---|
| Highly unstable | 0.2 m |
| Moderately unstable | 0.5 m |
| Slightly unstable | 1.0 m |

### 5.3 Baseline Schedulers

All methods share the same plant and channel parameters.

| Method | Uplink policy |
|---|---|
| **PureET** | Transmits only when local innovation crosses $\delta_i^{\text{s}}$; no pulls and no SER–SINR test |
| **Round-Robin** (labelled "Periodic" in the figures) | Grants $M_{\text{UL}}$ slots cyclically in fixed order |
| **Max-AoI** | Grants slots to the $M_{\text{UL}}$ plants with the largest $\Delta_i^{\text{c}}(k)$ |
| **Random** | Picks $M_{\text{UL}}$ plants uniformly at random each slot |

### 5.4 Parameters Not Specified in the Paper

The simulation in this repository has to assume these values (Section 7.3), so its numbers differ from the paper's:

* Cart and pendulum masses, friction, and initial conditions
* LQR weights $\mathbf{Q}$ and $\mathbf{R}$, and noise covariances $\mathbf{Q}_w$ and $\mathbf{R}_v$
* Per-plant sensor thresholds $\delta_i^{\text{s}}$
* $\text{SER} _ {\max}$, $\Delta_{\text{decay}}$, and $\epsilon$
* Number of runs and random seeds, and how the outage range was sampled

### 5.5 Parameter Tuning Guide

These directions follow from the equations with the other parameters held fixed. They are design guidance, not results reported in the paper.

| Increase this | Direct effect | Trade-off |
|---|---|---|
| $\delta_i^{\text{s}}$ | Fewer sensor pushes | Larger unreported angle drift |
| $\text{SER} _ {\text{th}}$ | Condition B occurs less often | More commands and pulls to schedule |
| $\lambda$ | Condition B occurs more often at low SINR | Fewer wasted packets, but slower correction on poor links |
| $\tau^{\text{c}}$ | Pull requests are raised later | Less uplink traffic, but staler estimates |
| $\tau^{\text{a}}$ | Downlink boost starts later | Stale actuators wait longer for priority |
| $\beta$ | Stronger boost for stale actuators | Large command changes lose relative priority |
| $\Delta\theta_{\text{base}}$ | More commands dropped in Condition C | Less downlink traffic, but coarser control |
| $M_{\text{UL}}$, $M_{\text{DL}}$ | More plants served per slot | More radio resources reserved |

---

## 6. Results and Discussion

### 6.1 Per-Method Performance

**Control quality and joint cost** (lower is better)

| Method | $\theta_{\text{RMS}}$ (deg) | $\theta_{\max}$ (deg) | $u_{\text{Energy}}$ (N²s) | $J_{\text{cc}}$ |
|---|---:|---:|---:|---:|
| **Proposed (6G SL)** | **0.80** | **6.02** | **484** | **2969** |
| PureET | 1.95 | 9.56 | 28867 | 43728 |
| Round-Robin | 0.49 | 6.62 | 188 | 10728 |
| Max-AoI | 0.47 | 5.93 | 150 | 9881 |
| Random | 0.59 | 14.67 | 816 | 17280 |

**Communication and fairness**

| Method | UL utilization (%) | UL Tx (packets) | DL Tx (packets) | Jain index (1 s) |
|---|---:|---:|---:|---:|
| **Proposed (6G SL)** | **7.7** | **4610** | **21369** | **0.967** |
| PureET | 19.1 | 11443 | 11443 | 0.982 |
| Round-Robin | 75.7 | 45445 | 45445 | 1.000 |
| Max-AoI | 75.7 | 45445 | 45445 | 1.000 |
| Random | 75.7 | 45432 | 45432 | 0.999 |

Bold marks the proposed method, not the best value in each column.

**Metric definitions**

* $u_{\text{Energy}} = \sum u^2 T_s$: cumulative actuation energy.
* $J_{\text{cc}} = (J_{\text{tx}}^{\text{UL}} + J_{\text{tx}}^{\text{DL}}) \cdot (\theta_{\text{RMS}})^2$: joint communication-control cost.
* Jain index: per-segment fairness over 1 s windows.

> **Note on $J_{\text{cc}}$:** the tabulated values are close to $J_{\text{tx}}^{\text{UL}} \cdot (\theta_{\text{RMS}})^2$, without the downlink term in the paper's definition. For the proposed method, $4610 \times 0.80^2 \approx 2950$, whereas including downlink gives about 16600. The proposed method still has the lowest cost with downlink included, but by smaller margins. The values above are reproduced as published.

### 6.2 Tracking Error vs. Uplink Rate

<p align="center">
  <img src="figures/fig2-pareto-frontier.png" alt="Scatter plot of RMS angular tracking error against uplink packets per second for the five schedulers" width="680">
</p>
<p align="center"><b>Fig. 2.</b> Empirical Pareto frontier in the (transmission rate, angular tracking error) plane. Points toward the lower left are better.</p>

* **Proposed (6G SL):** 0.80° RMS error at about 77 packets/s. This is 9.9× less uplink traffic than the periodic baselines, with an error within about 0.33° of theirs.
* **Round-Robin and Max-AoI:** the lowest RMS errors (0.49° and 0.47°), at about 757 packets/s, because every plant is served whether or not it needs attention.
* **PureET:** about 191 packets/s, but the worst RMS error (1.95°) and a 9.56° peak.
* **Random:** a moderate RMS error (0.59°) but the worst peak excursion (14.67°).

### 6.3 Normalized Cost Comparison

<p align="center">
  <img src="figures/fig3-normalized-costs.png" alt="Bar chart of four normalized costs for the five schedulers" width="680">
</p>
<p align="center"><b>Fig. 3.</b> Angular RMS error, actuation switching energy, control transmission rate, and joint communication-control cost, each normalized to the worst-performing method.</p>

* The proposed method is the only one that stays below about 0.7 on all four axes.
* PureET has the lowest control transmission rate, but uses about 60× the actuation energy of the proposed method because silent drift needs large corrections.
* The published joint cost of the proposed method is about 14.7× below PureET, 5.8× below Random, and 3.3–3.6× below the periodic baselines.

### 6.4 Why Transmissions Are Suppressed

* **Condition C dominates.** Most suppression happens because the command change falls inside the deadband $\Delta_i^u$, not because the link is poor. This fits the high mean SINR of 9.77 dB; at lower SINR, suppression shifts toward Condition B.
* **Fairness cost is small.** Focusing bandwidth on active transients lowers the Jain index to 0.967 without starving any plant.
* **Scalability.** Sensor-side complexity is $\mathcal{O}(1)$, while the $\mathcal{O}(N)$ uniformity evaluations run at the edge controller. The authors argue that individual update rates degrade gracefully as $N$ grows; results are reported for $N = 30$ only.

---

## 7. Simulation Code and Results

This section reports results from the code in this repository. They are separate from the paper's results in Section 6.

### 7.1 How to Run

Python 3.10 or newer version is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python run_simulation.py     # all experiments, 1 to 2 minutes on 8 cores
python train_model.py        # training and evaluation, about 2 minutes
python -m pytest             # automated tests
```

Add `--quick` to either script for a short check. A quick run overwrites the saved results unless `--out` names another folder; for training, also set `--model`.

### 7.2 What Happens in Each Slot

1. Sensors measure their plants, and the uplink scheduler grants slots.
2. Fading decides which granted packets arrive. The estimator updates, and the controller-side AoI resets for plants that were heard.
3. The controller applies Algorithm 1, and the downlink scheduler grants slots.
4. Granted actuators apply their new command. All others hold the previous one.
5. The plants and the predictor advance by one slot.

### 7.3 Assumptions

Values the paper does not give are listed under "Assumed" in `config.py`. The main ones are:

| Quantity | Value |
|---|---|
| Cart mass, pendulum mass | 1.0 kg, 0.1 kg (point mass, no friction) |
| LQR weights | $\mathbf{Q}$ = diag(1, 1, 100, 10), $\mathbf{R}$ = 1 |
| Sensor threshold $\delta_i^{\text{s}}$ | 1.0° for every class |
| Initial angle | Gaussian, 2° standard deviation |
| SER cap, decay limit | 1000, 20 slots |

The plants follow the linear model of Eq. (1) at any angle. Very large angles therefore mean that control was lost; they are not physical positions.

**Outage sweep.** Results are averaged over outage probabilities of 5, 10, 15, 20, 30, 40, and 50 %. This is inferred, not stated in the paper: the average gives 75.7 % utilization, exactly the paper's baseline value, and the seven rates match the points in Fig. 2.

### 7.4 Method Comparison

Averages over seven outage levels and five seeds, 60 s each.

| Method | RMS angle (deg) | Energy (N²s) | UL utilization (%) | UL Tx | DL Tx | Jain (1 s) |
|---|---:|---:|---:|---:|---:|---:|
| **Proposed (6G SL)** | 0.74 | 427 | 24.1 | 14481 | 27573 | 0.951 |
| PureET | 1.52 | 11636 | 22.8 | 13690 | 13690 | 0.886 |
| Round-Robin | 0.73 | 2486 | 75.7 | 45396 | 45396 | 0.989 |
| Max-AoI | 0.50 | 148 | 75.7 | 45435 | 45435 | 0.994 |
| Random | 2.52 | 35173 | 75.8 | 45454 | 45454 | 0.970 |

<p align="center"><img src="results/tradeoff.png" alt="Tracking error against uplink rate for five methods across the outage sweep" width="680"></p>

<p align="center"><img src="results/costs.png" alt="Error, energy, uplink rate and downlink rate for each method" width="900"></p>

The Random and Round-Robin averages are dominated by loops that lose control at 40 to 50 % outage. At 10 % outage, their RMS errors are 0.53° and 0.50°.

**Compared with the paper**

| Finding | Paper | This simulation |
|---|---|---|
| Proposed method has lower error than PureET | 0.80° vs. 1.95° | 0.74° vs. 1.52° |
| Proposed method uses less energy than PureET | 60× less | 27× less |
| Uplink reduction against periodic methods | 9.9× | **3.1×** |
| Proposed method sends less uplink than PureET | Yes (4610 vs. 11443) | **No** (14481 vs. 13690) |
| Lower SINR shifts decisions to Condition B | Yes | Yes |

The uplink saving is the main result that was **not reproduced**. With a pull limit of 10 slots, pull requests alone keep the uplink near 200 to 300 packets/s. Halving and doubling the main assumed parameters did not bring it close to the paper's 77 packets/s, so the paper's implementation probably differs in a detail that is not published.

### 7.5 Closed-Loop Behaviour

<p align="center"><img src="results/traces.png" alt="Pendulum angle over five seconds for one plant per class, proposed method against PureET" width="720"></p>

PureET swings repeatedly because its actuators hold old commands until the next event. The proposed method keeps correcting from its prediction between measurements.

<p align="center"><img src="results/conditions.png" alt="Share of controller decisions A, B and C at each outage probability" width="640"></p>

As the channel worsens, the share of silent decisions (Condition B) rises from 29 % to 65 %.

### 7.6 Ablation: What Each Mechanism Contributes

Each variant removes one mechanism, at 10 % outage.

<p align="center"><img src="results/ablation.png" alt="Error, energy, uplink and downlink rate after removing each mechanism" width="900"></p>

* **Controller pull matters most.** Without it, RMS error doubles from 0.72° to 1.48°, although uplink traffic falls by 61 %.
* **The deadband halves downlink traffic**, from 1000 to 479 packets/s, with almost no change in error.
* **SER–SINR silence is a trade-off here.** It saves 14 % of uplink traffic but raises error from 0.57° to 0.72°.
* **Gain normalization has little effect** with these assumed plants.

Section 5.4 parameters are varied in `results/sensitivity.csv`.

---

## 8. Learned Pull Policy

### 8.1 Idea

The fixed rule pulls a measurement when it reaches a certain age. The learned policy instead predicts how wrong the current command is likely to be, and pulls only when that error matters. It replaces the SER, SINR, and AoI tests of Algorithm 1. Sensor pushes, the deadband, and slot arbitration stay the same. This is an extension by this repository and is not part of the paper.

```mermaid
flowchart LR
    F["Controller data<br/>age, estimate, last SER, class"] --> N["Neural network<br/>10 inputs, 2 × 64 units"]
    N --> E["Predicted command error"]
    E --> D{"Above threshold?"}
    D -- Yes --> P["Pull a measurement"]
    D -- No --> S["Stay silent"]
```

### 8.2 Training

| Step | Detail |
|---|---|
| Target | Command error as an angle, $\lvert \mathbf{K} _ i(\mathbf{x} _ i - \hat{\mathbf{x}} _ i) \rvert / \lvert K_{i,3} \rvert$, capped at 5° |
| Inputs | Only quantities the edge controller knows |
| Round 1 | Data from the fixed rule with four different age limits |
| Round 2 | Adds data gathered while the first model controls the pulls |
| Data | 188915 training, 63233 validation, and 62980 test samples |
| Split | By whole run, so no run appears in two splits |
| Optimizer | Adam with a decaying step size; stops when validation loss stops improving |

<p align="center"><img src="results/training/learning_curve.png" alt="Training and validation loss per epoch" width="560"> <img src="results/training/calibration.png" alt="Mean predicted error against mean actual error" width="400"></p>

### 8.3 Results

**Prediction on unseen test runs**

| Predictor | Mean absolute error | RMSE | R² |
|---|---:|---:|---:|
| **Neural network** | 0.311° | 0.475° | 0.569 |
| Lookup by class and age | 0.338° | 0.548° | 0.425 |

**Closed loop, five new seeds at outage levels not used in training**

| Outage | Pull rule | RMS angle (deg) | Uplink (packets/s) | Energy (N²s) |
|---:|---|---:|---:|---:|
| 10 % | Fixed (10 slots) | 0.756 | 255 | 216 |
| 10 % | **Learned** | 0.687 | 191 | 119 |
| 30 % | Fixed (10 slots) | 0.768 | 237 | 223 |
| 30 % | **Learned** | 0.695 | 187 | 121 |

The learned rule had lower error and lower uplink on all five seeds at both outage levels. Its threshold of 0.6° was chosen on separate runs. A better-tuned fixed rule narrows the gap: with a limit of 15 slots at 10 % outage it needs 184 packets/s, but its error is still 0.755°.

<p align="center"><img src="results/training/policy_tradeoff.png" alt="Error against uplink rate for the fixed and learned pull rules at two outage levels" width="820"></p>

The model was trained and tested on this simulator only. New plants, noise levels, or real hardware would need retraining.

---

## 9. Conclusion and Future Work

According to the paper, the framework approaches the tracking accuracy of periodic schedulers at a fraction of their uplink rate, while avoiding the estimation drift of pure event triggering. The authors name three directions for future work:

1. Formal stability and convergence guarantees under stochastic outages.
2. Downlink fading with PHY-layer link adaptation.
3. A learning-assisted Model Predictive Control layer above the existing communication substrate.

## 10. Acknowledgments

The authors acknowledge support from the Swedish Knowledge Foundation via the IRS TransTech, Mid Sweden University, and from the Center of Excellence Ex-Emerge at the University of L'Aquila, funded by the Italian Government under CIPE Resolution 70/2017.

## 11. References

1. P. Park et al., "Wireless network design for control systems: A survey," *IEEE Commun. Surv. Tutor.*, vol. 20, no. 2, pp. 978–1013, 2017.
2. W. Saad et al., "A vision of 6G wireless systems: Applications, trends, technologies, and open research problems," *IEEE Netw.*, vol. 34, no. 3, pp. 134–142, 2020.
3. R. D. Yates et al., "Age of information: An introduction and survey," *IEEE J. Sel. Areas Commun.*, vol. 39, no. 5, pp. 1183–1210, 2021.
4. O. Ayan et al., "Age-of-information vs. value-of-information scheduling for cellular networked control systems," in *ACM/IEEE ICCPS*, 2019, pp. 109–117.
5. S. Trimpe et al., "Event-based state estimation with variance-based triggering," *IEEE Trans. Automat. Contr.*, vol. 59, no. 12, pp. 3266–3281, 2014.
6. X. Wang et al., "Event-triggering in distributed networked control systems," *IEEE Trans. Automat. Contr.*, vol. 56, no. 3, pp. 586–601, 2010.
7. D. Gündüz et al., "Beyond transmitting bits: Context, semantics, and task-oriented communications," *IEEE J. Sel. Areas Commun.*, vol. 41, no. 1, pp. 5–41, 2022.
8. W. Wu et al., "Goal-oriented semantic communications for robotic waypoint transmission: The value and age of information approach," *IEEE Trans. Wireless Commun.*, vol. 23, no. 12, pp. 18903–18915, 2024.
9. Y. Wang et al., "Goal-oriented transmission scheduling for energy-efficient wireless networked control in SAGIN: An AoI-thresholding mechanism," *IEEE Trans. Veh. Technol.*, vol. 73, no. 8, pp. 11503–11517, 2024.
10. J. Cao et al., "Goal-oriented communication, estimation, and control over bidirectional wireless links," *IEEE Trans. Commun.*, vol. 73, no. 5, pp. 3031–3045, 2025.
11. P. Agheli et al., "Integrated push-and-pull update model for goal-oriented effective communication," *IEEE Trans. Commun.*, vol. 73, no. 11, pp. 10914–10928, 2025.
12. P. Jia et al., "Goal-oriented digital twin for operational loss minimization in 6G-enabled industrial systems: A joint sensing and control approach," *IEEE Trans. Ind. Informat.*, vol. 22, no. 3, pp. 2505–2516, 2026.
13. X. Fang et al., "Sensing-communication-computing-control closed-loop optimization for 6G digital twin-empowered robotic systems," *IEEE J. Sel. Areas Commun.*, vol. 43, no. 10, pp. 3330–3346, 2025.
14. O. Ayan et al., "Enabling communication and control co-design in 6G networks," in *IEEE CSCN*, 2024, pp. 8–13.
15. Q. Li et al., "A novel communication and control co-design method for wireless control systems: A communication perspective," *IEEE Internet Things J.*, vol. 12, no. 16, pp. 33858–33869, 2025.

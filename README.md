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

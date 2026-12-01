# RGB-Only Visual Tracking and Dynamic Fleet Topology for Underwater ROVs

## 1. Problem Definition

Consider a fleet of $N$ underwater ROVs. Each vehicle has:

- An RGB camera
- A calibrated lens and underwater housing
- One or more QR codes attached to every other vehicle
- An onboard state estimator
- No inter-vehicle communication

Each ROV estimates the relative pose of visible vehicles using only camera observations. A vehicle may track a designated leader, but it should switch to another target when the current target becomes unreliable or unavailable.

Let vehicle $i$'s local estimate of vehicle $j$'s pose be

$$
\hat{\mathbf{T}}_{ij}(t)
=
\begin{bmatrix}
\hat{\mathbf{R}}_{ij}(t) & \hat{\mathbf{p}}_{ij}(t)\\
0 & 1
\end{bmatrix}
\in SE(3)
$$

where:

- $\hat{\mathbf{p}}_{ij}$ is the relative position of vehicle $j$
- $\hat{\mathbf{R}}_{ij}$ is the relative orientation
- $t$ is the current time

The vehicle does not need to know the global pose of the observed ROV. For fleet control, relative pose estimates are sufficient.

---

## 2. RGB-Only QR Pose Estimation

### 2.1 QR Marker Configuration

Every ROV should carry a unique visual identity, preferably using:

- A unique QR code ID
- Known physical marker dimensions
- Multiple QR codes on different faces
- A rigidly known transformation from each QR code to the vehicle body frame

For marker $k$ on vehicle $j$, define

$$
\mathbf{T}_{B_jM_{jk}}
$$

as the fixed transform from vehicle $j$'s body frame to marker frame $M_{jk}$.

A single planar QR code can estimate pose when sufficiently many corners are visible. Multiple markers improve:

- Orientation observability
- Range robustness
- Occlusion tolerance
- Pose verification
- Tracking during vehicle rotation

### 2.2 Camera Pose Estimation

Detect the four QR corners in the image:

$$
\mathbf{u}_{k,l} =
\begin{bmatrix}
u_{k,l} & v_{k,l}
\end{bmatrix}^T,
\qquad l \in \{1,\ldots,4\}
$$

Given the known 3D marker corners $\mathbf{X}_{k,l}$, estimate the camera-to-marker pose using PnP:

$$
\hat{\mathbf{T}}_{CM_{jk}}
=
\arg\min_{\mathbf{T}}
\sum_{k,l}
\rho\left(
\left\|
\pi(\mathbf{K},\mathbf{T}\mathbf{X}_{k,l})
-
\mathbf{u}_{k,l}
\right\|^2
\right)
$$

where:

- $\mathbf{K}$ is the RGB camera intrinsic matrix
- $\pi$ is the camera projection function
- $\rho$ is a robust loss function

The relative body pose is then

$$
\hat{\mathbf{T}}_{C B_j}
=
\hat{\mathbf{T}}_{C M_{jk}}
\mathbf{T}_{M_{jk}B_j}
$$

If the observing vehicle has an estimated body-to-camera transform $\mathbf{T}_{B_iC_i}$,

$$
\hat{\mathbf{T}}_{B_iB_j}
=
\mathbf{T}_{B_iC_i}
\hat{\mathbf{T}}_{C_iB_j}
$$

where

$$
\hat{\mathbf{T}}_{C_iB_j}
=
\hat{\mathbf{T}}_{C_iM_{jk}}
\mathbf{T}_{M_{jk}B_j}
$$

### 2.3 Temporal Filtering

The QR pose should not be used directly as a control signal. Each ROV should maintain a local relative-pose filter, such as an EKF or factor-graph estimator:

$$
\mathbf{x}_{ij}
=
\begin{bmatrix}
\mathbf{p}_{ij} &
\mathbf{v}_{ij} &
\boldsymbol{\theta}_{ij} &
\boldsymbol{\omega}_{ij}
\end{bmatrix}^T
$$

Prediction:

$$
\mathbf{x}_{ij,k+1}
=
f(\mathbf{x}_{ij,k},\mathbf{u}_{i,k},\Delta t)
+
\mathbf{w}_k
$$

Vision update:

$$
\mathbf{z}_{ij,k}
=
h(\mathbf{x}_{ij,k})+\mathbf{v}_k
$$

The covariance $\mathbf{\Sigma}_{ij}$ is important because tracking decisions should depend not only on whether a QR code is detected, but also on how reliable the resulting pose is.

---

## 3. Visibility and Tracking Graph

At time $t$, define a directed graph

$$
\mathcal{G}(t) = (\mathcal{V},\mathcal{E}(t))
$$

where:

- $\mathcal{V}=\{1,\ldots,N\}$ represents the ROVs
- A directed edge $(i,j)\in\mathcal{E}(t)$ means ROV $i$ can currently estimate the pose of ROV $j$

The graph is directed because visibility is asymmetric:

$$
(i,j)\in\mathcal{E}(t)
\;\not\Rightarrow\;
(j,i)\in\mathcal{E}(t)
$$

For each potential observation edge, define a binary variable

$$
x_{ij}(t) \in \{0,1\}
$$

where $x_{ij}(t)=1$ means that vehicle $i$ selects vehicle $j$ as its current visual tracking target.

Each edge has a time-varying quality score:

$$
q_{ij}(t) =
w_r q_{ij}^{\text{range}}
+
w_a q_{ij}^{\text{angle}}
+
w_s q_{ij}^{\text{size}}
+
w_c q_{ij}^{\text{confidence}}
+
w_p q_{ij}^{\text{persistence}}
-
w_\Sigma q_{ij}^{\text{uncertainty}}
$$

Possible terms include:

### Range Quality

$$
q_{ij}^{\text{range}}
=
\exp\left(
-\frac{(d_{ij}-d_{\text{ideal}})^2}{2\sigma_d^2}
\right)
$$

### Marker Size Quality

A QR code that occupies too few pixels is unreliable. A quality term can be based on detected marker area:

$$
q_{ij}^{\text{size}}
=
\operatorname{clip}
\left(
\frac{A_{ij}-A_{\min}}{A_{\max}-A_{\min}},
0,1
\right)
$$

### Viewing-Angle Quality

For a planar QR marker, front-facing observations are preferable:

$$
q_{ij}^{\text{angle}}
=
\max(0,\mathbf{n}_{jk}^{T}\mathbf{v}_{ijk})
$$

### Detection Confidence

This can combine:

- QR decoding confidence
- Reprojection error
- Number of visible corners
- Number of observed markers
- Pose covariance
- Consecutive successful detections

For example,

$$
q_{ij}^{\text{confidence}}
=
\exp\left(-\frac{e_{ij}^{\text{reproj}}}{\sigma_e}\right)
\cdot
\exp\left(-\lambda_{\max}(\mathbf{\Sigma}_{ij})\right)
$$

---

## 4. Local Target-Selection Optimization

Because the ROVs do not communicate, each vehicle must solve its own local optimization problem.

For vehicle $i$, define:

$$
\mathcal{N}_i(t)
=
\left\{
j \neq i \mid (i,j)\in\mathcal{E}(t)
\right\}
$$

This is the set of vehicles currently visible or recently trackable by vehicle $i$.

Let $y_{ij}$ indicate that $i$ selects $j$ as its tracking target. The local optimization is:

$$
\begin{aligned}
\max_{\{y_{ij}\}}
\quad &
\sum_{j\in\mathcal{N}_i(t)}
y_{ij}
\left[
\alpha q_{ij}(t)
+
\beta b_{ij}(t)
+
\gamma c_{ij}(t)
\right]
\\
&-
\lambda_{\text{switch}}
\sum_{j\in\mathcal{N}_i(t)}
y_{ij}
\mathbf{1}[j\neq j_i^{\text{old}}]
\\
&-
\lambda_{\text{motion}}
\sum_{j\in\mathcal{N}_i(t)}
y_{ij}
E_{ij}^{\text{maneuver}}
\\
&-
\lambda_{\text{risk}}
\sum_{j\in\mathcal{N}_i(t)}
y_{ij}
R_{ij}(t)
\end{aligned}
$$

subject to

$$
\sum_{j\in\mathcal{N}_i(t)} y_{ij} \leq 1
$$

$$
y_{ij}\in\{0,1\}
$$

where:

- $q_{ij}$: visual tracking quality
- $b_{ij}$: mission benefit of tracking vehicle $j$
- $c_{ij}$: continuity or persistence of tracking $j$
- $E_{ij}^{\text{maneuver}}$: expected energy or motion cost
- $R_{ij}$: collision, occlusion, or loss risk
- $j_i^{\text{old}}$: currently selected target
- $\lambda_{\text{switch}}$: switching penalty

If there is no mission preference among vehicles, set $b_{ij}=0$. If the original leader is preferred, define

$$
b_{ij} =
\begin{cases}
b_{\text{leader}}, & j=L\\
b_{\text{backup}}, & j\neq L
\end{cases}
$$

with

$$
b_{\text{leader}} > b_{\text{backup}}
$$

The selected target is

$$
j_i^\star(t)
=
\arg\max_{j\in\mathcal{N}_i(t)}
J_{ij}(t)
$$

where $J_{ij}$ is the edge score in the objective.

---

## 5. Dynamic Topology Switching

A topology switch occurs when vehicle $i$ changes its selected outgoing edge:

$$
(i,j_i^{\text{old}})
\rightarrow
(i,j_i^\star)
$$

Switching should not occur for a single bad frame. A practical switching condition is:

$$
J_{i j_i^\star}(t)
>
J_{i j_i^{\text{old}}}(t)
+
\Delta_{\text{hyst}}
$$

for at least $T_{\text{confirm}}$ seconds.

The current target is considered lost if

$$
q_{i j_i^{\text{old}}}(t)
<
q_{\min}
$$

for a timeout interval $T_{\text{lost}}$.

Thus, switching is triggered when either:

$$
\begin{aligned}
&\text{target lost for } T_{\text{lost}},
\\
&\text{or}\\
&J_{i j_i^\star}
-
J_{i j_i^{\text{old}}}
>
\Delta_{\text{hyst}}
\text{ for } T_{\text{confirm}}.
\end{aligned}
$$

This gives the topology a hysteresis mechanism, preventing rapid oscillations between vehicles.

A finite-state implementation could use:

1. **TRACKING** — maintain the current target
2. **DEGRADED** — target quality is declining
3. **SEARCHING** — reacquire the current target
4. **SWITCH_CANDIDATE** — evaluate alternatives
5. **TRACKING_BACKUP** — follow another vehicle
6. **RETURN_TO_PRIMARY** — switch back when the preferred vehicle is reliable again

---

## 6. Fleet-Level Graph Objective

Although decisions are decentralized, the desired fleet behavior can be expressed as a global graph optimization.

Let $x_{ij}$ represent selected directed tracking edges. A global objective can be written as:

$$
\begin{aligned}
\max_{\mathbf{x}}
\quad &
\sum_{i=1}^{N}
\sum_{j\neq i}
x_{ij}
\left(
w_q q_{ij}
+
w_m m_{ij}
+
w_c c_{ij}
-
w_e e_{ij}
-
w_r r_{ij}
\right)
\\
&+
w_{\text{conn}} \Phi_{\text{connectivity}}(\mathcal{G})
+
w_{\text{cov}} \Phi_{\text{coverage}}(\mathcal{G})
-
w_{\text{sw}} \Phi_{\text{switches}}(\mathbf{x})
\end{aligned}
$$

subject to

$$
\sum_{j\neq i}x_{ij}\leq d_i^{\max}
$$

where $d_i^{\max}$ is the maximum number of targets vehicle $i$ can track.

If each vehicle tracks exactly one target:

$$
\sum_{j\neq i}x_{ij}=1
$$

for vehicles that have an available target.

### 6.1 Connectivity Objective

If the goal is to keep the fleet visually connected, the selected graph should contain a directed spanning structure. A leader-rooted arborescence can be used if every vehicle must ultimately have a visual path to a designated leader.

Let $L$ be the leader. Require every vehicle to have a directed path toward $L$, or equivalently a directed spanning arborescence rooted at $L$.

This can be represented using flow variables $f_{ij}$:

$$
0 \leq f_{ij} \leq (N-1)x_{ij}
$$

and flow conservation:

$$
\sum_{j\neq i}f_{ji}
-
\sum_{j\neq i}f_{ij}
=
1,
\qquad i\neq L
$$

$$
\sum_{j\neq L}f_{Lj}
-
\sum_{j\neq L}f_{jL}
=
N-1
$$

This enforces a connected leader-rooted visual network when communication is available centrally.

In the no-communication case, this is a design objective, not something each ROV can enforce globally. Each vehicle can only optimize the local portion of the graph that it observes.

### 6.2 Algebraic Connectivity

For an undirected approximation of the visual graph, one could maximize the second-smallest Laplacian eigenvalue:

$$
\max \lambda_2(\mathbf{L}(\mathcal{G}))
$$

where $\lambda_2$ is the algebraic connectivity of the graph.

However, because visual tracking is directional, a directed reachability or rooted-arborescence constraint is generally more appropriate than ordinary algebraic connectivity.

---

## 7. Decentralized Implementation

Since no vehicle communicates with the others, vehicle $i$ maintains only:

$$
\mathcal{M}_i(t)
=
\left\{
\hat{\mathbf{T}}_{ij},
\mathbf{\Sigma}_{ij},
q_{ij},
t_{ij}^{\text{last}},
j
\right\}
$$

for locally observed vehicles.

Its decision loop is:

```text
for each camera frame:
    detect QR codes
    decode vehicle IDs
    estimate relative pose with PnP
    update relative-pose filter
    update tracking quality for each visible vehicle

remove or degrade stale observations

for each candidate target j:
    compute J_ij

if current target is valid:
    keep it unless a candidate beats it by hysteresis margin
else:
    select highest-scoring valid candidate

execute visual-servoing behavior toward selected target
```

The local objective is therefore:

$$
j_i^\star
=
\arg\max_{j\in\mathcal{C}_i}
J_{ij}
$$

where $\mathcal{C}_i$ includes:

- Currently visible vehicles
- Recently visible vehicles within a prediction timeout
- Mission-approved backup vehicles

This is a decentralized greedy solution to the global graph optimization.

---

## 8. Tracking Control

Once vehicle $i$ selects vehicle $j$, it can regulate the relative pose:

$$
\mathbf{e}_p
=
\hat{\mathbf{p}}_{ij}
-
\mathbf{p}_{ij}^{\text{desired}}
$$

$$
\mathbf{e}_R
=
\operatorname{Log}
\left(
\mathbf{R}_{ij}^{\text{desired}T}
\hat{\mathbf{R}}_{ij}
\right)
$$

A visual-servoing control law could be:

$$
\mathbf{u}_i
=
-\mathbf{K}_p\mathbf{e}_p
-
\mathbf{K}_R\mathbf{e}_R
-
\mathbf{K}_v\hat{\mathbf{v}}_{ij}
$$

with velocity and acceleration limits.

The desired relative pose should maintain:

- A safe separation distance
- A QR-code-visible viewing angle
- Sufficient marker pixel size
- Low occlusion probability
- Acceptable energy expenditure

Thus, tracking is not only target selection. The vehicle should also move to preserve the quality of its selected outgoing edge.

---

## 9. Important Limitation of the No-Communication Assumption

Without communication, the fleet cannot guarantee:

- Globally consistent target assignments
- A globally connected visual graph
- Collision-free coordination
- Unique leader succession
- Consistent global coordinates
- That two vehicles are not independently tracking the same backup

Each vehicle can only make a locally rational decision from its own visual history.

Therefore, the achievable formulation is:

$$
\boxed{
\text{Decentralized partially observed dynamic graph optimization}
}
$$

More formally, each ROV solves a local partially observable decision problem:

$$
\pi_i^\star
=
\arg\max_{\pi_i}
\mathbb{E}
\left[
\sum_{t=0}^{T}
\gamma^t
U_i
\left(
q_{ij_i(t)},
\mathbf{\Sigma}_{ij_i(t)},
\text{energy},
\text{switches}
\right)
\right]
$$

where $\pi_i$ maps the vehicle's private observation history to:

- Target selection
- Motion commands
- Search behavior
- Return-to-primary behavior

This is closely related to a decentralized partially observable Markov decision process, or Dec-POMDP, but with no shared observations or communication.

---

## 10. Recommended Practical Objective

For an implementable system, use the following local score:

$$
\boxed{
J_{ij}
=
w_1 q_{ij}^{\text{pose}}
+
w_2 q_{ij}^{\text{range}}
+
w_3 q_{ij}^{\text{angle}}
+
w_4 q_{ij}^{\text{persistence}}
+
w_5 q_{ij}^{\text{mission}}
-
w_6 \operatorname{tr}(\mathbf{\Sigma}_{ij})
-
w_7 E_{ij}
-
w_8 \mathbf{1}[j\neq j_i^{\text{old}}]
}
$$

Then choose

$$
\boxed{
j_i^\star
=
\arg\max_j J_{ij}
}
$$

with:

- A detection timeout
- A switching hysteresis margin
- A minimum confirmation duration
- A preferred-leader bias
- A fallback search mode
- A maximum allowed target age

The corresponding fleet graph is

$$
\boxed{
\mathcal{G}(t)
=
\left(
\mathcal{V},
\left\{
(i,j):j=j_i^\star(t)
\right\}
\right)
}
$$

Dynamic topology switching is therefore the process of optimizing this time-varying set of directed visual edges while balancing pose quality, graph connectivity, energy, risk, and switching stability.

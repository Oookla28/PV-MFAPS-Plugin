# From Feedback Residuals to a Finite Action Plan

This technical note specifies the mathematical contract owned by **PV-MFAPS Plugin**. The host trainer retains control over the backbone, optimizer, data pipeline, and checkpoint lifecycle; the plug-in maps a measurable encoder-gradient discrepancy onto a finite, auditable classwise action plan.

## 1. Two readout heads, one measurable question

Let $\psi_t$ denote the encoder parameters at step $t$, $W_t$ the current native readout, and $\widetilde{W}_t$ a FIT-only reference readout obtained by short inner refinement on the current representation. On a fixed mini-batch $\{(x_i, y_i)\}_{i=1}^{m}$, evaluate both heads under the same classification loss:

$$
L(\psi, W) = \frac{1}{m}\sum_{i=1}^{m} \ell\!\left(W z_{\psi}(x_i),\, y_i\right).
$$

The current and reference readouts induce two encoder gradients:

$$
g_t = \nabla_{\psi} L(\psi_t, W_t), \qquad \widetilde{g}_t = \nabla_{\psi} L(\psi_t, \widetilde{W}_t).
$$

Their difference defines the **feedback residual**:

$$
e_t = g_t - \widetilde{g}_t.
$$

The vector $e_t$ answers one narrow, directly measurable question: how much does the encoder update change when the current readout is replaced by a locally refined readout on the same FIT batch?

To compare this discrepancy across batches and training stages, define the scale-normalized diagnostic:

$$
\kappa_t = \frac{\lVert e_t \rVert_2}{\lVert \widetilde{g}_t \rVert_2 + \delta},
$$

where $\delta > 0$ prevents division near zero. The scalar $\kappa_t$ is a trajectory-level diagnostic rather than a population generalization bound, and should be logged alongside the checkpoint, FIT batch, loss definition, and calibration source that produced it.

## 2. A minimal two-class example

Consider $C = 2$ classes and two candidate actions, $(0, 0)$ and $(1, 0.25)$, with FIT calibration quantities:

$$
A_1 = A_2 = 1, \qquad \rho_1 = 0.9, \qquad \rho_2 = 0.7, \qquad \sigma_1 = \sigma_2 = 0.1, \qquad n_1 = n_2 = 10.
$$

Under the native action $(0, 0)$, both classes retain proxy risk $1$. With stability growth factor $\xi = 1.01$, applying the refined action $(1, 0.25)$ yields:

$$
U_1(1, 0.25) = 0.75^2 \times 0.9^2 + 0.25^2 \times \frac{0.1^2}{10} \times 1.01 \approx 0.4557,
$$

$$
U_2(1, 0.25) = 0.75^2 \times 0.7^2 + 0.25^2 \times \frac{0.1^2}{10} \times 1.01 \approx 0.2757.
$$

When the budget permits only one refined action under uniform class weights, the allocator selects class 2 because it yields the larger risk reduction ($0.7243$ vs. $0.5443$). No heuristic tie-breaker is needed: calibration populates the risk table, the discrete grid defines feasible actions, and the budget fixes how many refinements can be funded.

## 3. The classwise risk table

For class $c \in \{1, \dots, C\}$ and discrete action $a = (k, \alpha)$, the general blended risk proxy is:

$$
U_c(k, \alpha) = (1 - \alpha)^2 A_c \rho_c^{2k} + \alpha^2 \frac{\sigma_c^2}{n_c}\xi^k.
$$

The first term captures the residual component that contracts at rate $\rho_c^{2k}$ with additional inner steps. The second term models variance inflation as a function of batch variation $\sigma_c$, FIT support $n_c$, and per-step stability factor $\xi > 0$.

Here $A_c$, $\rho_c$, $\sigma_c$, and $n_c$ are FIT-only calibration quantities. In `allocator_core.py`, the default offline helper `risk_envelope` evaluates the $\alpha$-free upper-bound form

$$
U_c(k) = A_c \rho_c^{2k} + \frac{\sigma_c^2}{n_c}\xi^k,
$$

while enforcing the legality rule $k = 0 \implies \alpha = 0$. Host trainers with an empirically measured or domain-specific risk table may pass those values directly to the discrete solver instead of relying on the default proxy.

## 4. Budgeted discrete optimization

Let $q_c$ denote the normalized class frequency ($\sum_{c=1}^{C} q_c = 1$), $\mu \ge 0$ the macro-risk weight, $\nu_c \ge 0$ an optional tail-group emphasis, $d_c(a_c)$ the action cost, and $B \ge 0$ the total budget. The allocation problem is:

$$
\min_{a_1, \dots, a_C \in \mathcal{A}} \sum_{c=1}^{C} \left(\frac{\mu}{C} + \nu_c\right) U_c(a_c)
\quad \text{s.t.} \quad
\sum_{c=1}^{C} d_c(a_c) \le B,
$$

with optional hard caps on average risk ($\frac{1}{C}\sum_{c=1}^{C} U_c(a_c) \le \tau_{\mathrm{macro}}$) and protected tail classes $\mathcal{T}$ ($\max_{c \in \mathcal{T}} U_c(a_c) \le \tau_{\mathrm{tail}}$).

Actions are drawn from a finite set:

$$
\mathcal{A} = \{(0, 0),\; (1, \alpha_1),\; (2, \alpha_2),\; (4, \alpha_4),\; \dots\},
$$

with the invariant $k = 0 \implies \alpha = 0$. Restricting allocation to a finite grid keeps every per-class decision transparent and directly serializable into a run manifest.

## 5. Pareto-frontier dynamic programming

After processing classes $1, \dots, j$, a dynamic-programming state is represented by the tuple:

$$
S_j = (b_j, r_j, s_j, \pi_j),
$$

where $b_j \in \mathbb{Z}_{\ge 0}$ is the quantized cumulative cost, $r_j$ is the accumulated unweighted risk, $s_j$ is the weighted objective, and $\pi_j$ is the selected action prefix.

Extending $S_j$ with action $a$ for class $j + 1$ produces:

$$
S_{j+1} = \left(b_j + \tilde{d}_{j+1}(a),\; r_j + U_{j+1}(a),\; s_j + w_{j+1} U_{j+1}(a),\; \pi_j \cup \{a\}\right),
$$

where $w_{j+1} = \mu / C + \nu_{j+1}$. States exceeding the quantized budget $B_I$ or the total macro-risk cap $C \cdot \tau_{\mathrm{macro}}$ are pruned immediately. Within each quantized cost bucket $b_j$, a state is dominated if another state attains both no larger $r_j$ and no larger $s_j$. Retaining only the 2D Pareto frontier in $(r_j, s_j)$ preserves exact optimality for the discrete quantized problem even when `macro_cap` is active.

To prevent floating-point rounding from violating the original budget $B$, the solver applies conservative integer quantization at scale $S$ (`budget_scale`, default `1000`):

$$
\tilde{d}_c(a_c) = \left\lceil \max\!\left(0, d_c(a_c)\right) \cdot S \right\rceil, \qquad B_I = \left\lfloor B \cdot S \right\rfloor.
$$

The returned certificate (`OPTIMAL_DISCRETE_QUANTIZED_COST`) records the action grid, quantization scale, selected actions, actual floating-point cost, budget slack, objective, and frontier sizes. Exact optimality holds strictly with respect to the supplied risk table, action set, and quantized cost model, not as a population-level statistical guarantee.

## 6. Why Fused execution reduces work

A naive Legacy execution path evaluates native, reference, and solver actions through separate branches, invoking the encoder repeatedly on the same mini-batch. The Fused path computes the shared representation once:

$$
H = \mathrm{Encoder}(X),
$$

and reuses $H$ across readout branches:

$$
Z_{\mathrm{native}} = W_t H, \qquad Z_{\mathrm{ref}} = \widetilde{W}_t H.
$$

Valid Legacy vs. Fused comparisons must preserve identical logical action sequences:

$$
\text{logical actions}_{\mathrm{Legacy}} = \text{logical actions}_{\mathrm{Fused}},
$$

while reducing physical encoder work:

$$
\text{physical forwards}_{\mathrm{Fused}} < \text{physical forwards}_{\mathrm{Legacy}}.
$$

`ExecutionTrace` records logical and physical counters independently. Host equivalence audits should reset model weights, optimizer states, data order, and RNG seeds identically across both paths, and measure GPU latency with explicit CUDA synchronization.

## 7. Reproducibility checklist for host runs

A complete host integration should archive the following artifacts per run:

1. FIT calibration arrays and their source content hash;
2. fixed class ordering, discrete action grid, and budget scale;
3. selected $(k_c, \alpha_c)$ plan and exact DP certificate;
4. logical native, reference, and solver step counters;
5. physical encoder forward and backward counters;
6. FIT metrics, held-out evaluation metrics (with `held_reads_max == 0` during FIT), FLOPs, and synchronized wall-clock timing;
7. frozen checkpoint, configuration hash, and post-freeze evaluation manifest.

Under this contract, PV-MFAPS owns measurement, discrete allocation, and execution tracing, while the host trainer retains full control over data splits, model architecture, and evaluation governance.

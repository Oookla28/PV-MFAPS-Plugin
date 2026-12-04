<div align="center">

# PV-MFAPS Plugin

**Feedback-Aware Finite-Action Precision Allocation for Long-Tailed Training**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f.svg)](LICENSE)
[![Version](https://img.shields.io/badge/Version-0.1.0-6e7681.svg)](CITATION.cff)

[Overview](#overview) · [Architecture](#architecture-and-module-map) · [Formulation](#problem-formulation) · [Quickstart](#quickstart) · [Python API](#python-api) · [Reference Results](#reference-measurements) · [Applications](#broader-applicability-geography-and-ai4s) · [Citation](#citation)

</div>

---

## Overview

Standard long-tailed learning interventions (class reweighting, logit adjustment, and balanced sampling) reshape the classification objective, but leave a second-order bottleneck unaddressed in joint encoder-readout training. A classifier head $W_t$ can produce plausible logits while still backpropagating an encoder gradient that diverges substantially from the gradient induced by a locally refined readout $\widetilde{W}_t$ evaluated on the same representation. For tail classes with scarce support, this feedback mismatch compounds across epochs.

**PV-MFAPS Plugin** is a lightweight, host-agnostic layer that turns this feedback discrepancy into an explicit, budget-constrained classwise allocation policy without taking over your training loop. The host trainer retains full ownership of the backbone, optimizer, data pipeline, and checkpoint lifecycle; the plug-in contributes three cleanly decoupled operations:

1. **Measure:** quantify the encoder-gradient discrepancy between the current readout $W_t$ and a FIT-only locally refined reference readout $\widetilde{W}_t$.
2. **Allocate:** solve a discrete, budget-constrained classwise action plan $(k_c, \alpha_c)$ via exact Pareto-frontier dynamic programming (with optional macro-risk caps and tail-minimax mode) and emit an auditable solver certificate.
3. **Execute & Audit:** apply the selected plan through a single-pass `FusedExecutor` hook that reuses one encoder activation across readout branches while logging logical actions and physical hardware work separately.

---

## Architecture and Module Map

<p align="center">
  <img src="docs/architecture_supplied.png" alt="PV-MFAPS plug-in architecture" width="880">
</p>

**Figure 1.** Left: end-to-end step flow from FIT-only feedback calibration through Pareto-frontier DP allocation to Legacy/Fused execution and post-freeze evaluation. Right: (a) feedback residual estimation between $W_t$ and $\widetilde{W}_t$, (b) finite-action Pareto frontier under budget $B$, and (c) single-forward feature reuse in Fused execution ([full-resolution image](docs/architecture_supplied.png)).

Each module in `src/pv_mfaps_plugin/` isolates a single responsibility so host trainers can adopt the full stack or swap individual layers:

| Module | Responsibility | Key Exports / Entrypoints |
|---|---|---|
| [`allocator_core.py`](src/pv_mfaps_plugin/allocator_core.py) | Exact discrete solver over quantized budgets with 2D Pareto pruning, optional macro/tail risk caps, and discrete tail-minimax enumeration | `solve_pv_mfaps_dp`, `solve_minimax_dp`, `risk_envelope`, `Action` |
| [`policy.py`](src/pv_mfaps_plugin/policy.py) | Host-facing policy builder that validates FIT calibration arrays, enforces legality ($k_c = 0 \implies \alpha_c = 0$), and serializes plans with certificates | `build_plan`, `plan_from_json`, `ActionPlan` |
| [`fused.py`](src/pv_mfaps_plugin/fused.py) | Single-pass execution hook reusing one encoder forward per batch while separating logical policy counters from physical encoder counters | `FusedExecutor`, `ExecutionTrace`, `trace_summary` |
| [`losses.py`](src/pv_mfaps_plugin/losses.py) | Shared long-tail classification objectives ensuring native and reference readout branches operate under an identical loss contract | `balanced_softmax_loss`, `logit_adjusted_cross_entropy` |
| [`evaluation.py`](src/pv_mfaps_plugin/evaluation.py) | Split-isolated CLI aggregator for executed FIT runs (auditing `held_reads == 0`) with post-freeze delegation to host held-out evaluation | `python -m pv_mfaps_plugin.evaluation` |

### Key Design Decisions

- **2D Pareto-frontier DP (`allocator_core.py`):** Rather than keeping a single best objective per cost bucket, `_prune` retains the non-dominated `(risk_sum, objective)` frontier at every quantized cost level. This keeps the DP exact even when a hard average-risk constraint (`macro_cap`) is active alongside weighted-objective minimization.
- **Conservative Cost Quantization:** Action costs are rounded *upward* ($\lceil \max(0, d_c) \cdot S \rceil$) while the total budget is rounded *downward* ($\lfloor B \cdot S \rfloor$, default $S = 1000$). Every feasible quantized solution is therefore strictly guaranteed to satisfy the original floating-point budget constraint without rounding overflow.
- **Dual-Counter Execution Tracing (`fused.py`):** `ExecutionTrace` records `logical_native`, `logical_reference`, and `logical_solver_steps` independently from `physical_encoder_forwards` and `physical_encoder_backwards`. Legacy and Fused runs can thus be audited for identical logical action sequences while verifying physical compute savings.
- **Strict FIT / HELD Separation (`evaluation.py`):** FIT aggregation scans only `status == "EXECUTED"` rows under `<run-dir>/matched/*.json` and surfaces `held_reads_max` in every summary. Held-out evaluation (`--split held`) requires an explicit freeze manifest (`PR_FIT_FREEZE_MANIFEST.json`) and delegates to the host runtime.

---

## Problem Formulation

A self-contained derivation with a worked two-class numerical example is maintained in [`docs/derivation.md`](docs/derivation.md):

1. [Feedback residual and normalized gap](docs/derivation.md#1-two-readout-heads-one-measurable-question)
2. [Minimal two-class worked example](docs/derivation.md#2-a-minimal-two-class-example)
3. [Classwise risk table](docs/derivation.md#3-the-classwise-risk-table)
4. [Budgeted discrete optimization](docs/derivation.md#4-budgeted-discrete-optimization)
5. [Pareto-frontier dynamic programming](docs/derivation.md#5-pareto-frontier-dynamic-programming)
6. [Fused execution and feature reuse](docs/derivation.md#6-why-fused-execution-reduces-work)

### 1. Feedback Residual and Normalized Gap

Let $\psi_t$ denote the encoder parameters at step $t$, $W_t$ the current native readout, and $\widetilde{W}_t$ a FIT-only reference readout obtained via a short inner refinement on the current representation. Under a shared loss $L(\psi, W) = \frac{1}{m}\sum_{i=1}^{m}\ell(W z_{\psi}(x_i), y_i)$ on the same batch, define the encoder-gradient discrepancy and its scale-normalized diagnostic:

$$
e_t = \nabla_{\psi} L(\psi_t, W_t) - \nabla_{\psi} L(\psi_t, \widetilde{W}_t)
$$

$$
\kappa_t = \frac{\lVert e_t \rVert_2}{\lVert \nabla_{\psi} L(\psi_t, \widetilde{W}_t) \rVert_2 + \delta}
$$

where $\delta > 0$ prevents division near zero. The scalar $\kappa_t$ is a **trajectory-level diagnostic** tied to a specific checkpoint, FIT batch, loss definition, and calibration source; it is not treated as a population generalization bound.

### 2. Classwise Risk Envelope

For class $c \in \{1, \dots, C\}$ and discrete action $a = (k, \alpha)$, where $k \in \mathbb{Z}_{\ge 0}$ is the number of inner refinement steps and $\alpha \in [0, 1]$ is the reference-feedback mixing weight (with the legality invariant $k = 0 \implies \alpha = 0$), the general blended risk proxy in [`docs/derivation.md`](docs/derivation.md#3-the-classwise-risk-table) is:

$$
U_c(k, \alpha) = (1 - \alpha)^2 A_c \rho_c^{2k} + \alpha^2 \frac{\sigma_c^2}{n_c}\xi^k
$$

where $A_c \ge 0$ is the residual scale, $\rho_c \in [0, 1]$ is the contraction proxy, $\sigma_c \ge 0$ is the batch-variation proxy, $n_c > 0$ is the FIT calibration support, and $\xi > 0$ (default $1.01$) is a per-step stability growth factor (distinct from a CVaR tail level).

**Implementation note (`allocator_core.risk_envelope`):** In [`allocator_core.py`](src/pv_mfaps_plugin/allocator_core.py), the default offline helper evaluates the $\alpha$-free upper-bound proxy

$$
U_c(k) = A_c \rho_c^{2k} + \frac{\sigma_c^2}{n_c}\xi^k
$$

and pairs each $k > 0$ with the configured `alpha_grid` (forcing $\alpha = 0$ at $k = 0$). Increasing $k$ contracts the first term at rate $\rho_c^{2k}$ while inflating the variance term at rate $\xi^k$, so higher $k$ is not monotonically better for low-support tail classes. Host trainers with a custom risk model may pass calibrated risk values directly to the solver.

### 3. Budgeted Discrete Allocation and Tail-Minimax Mode

Given normalized class weights $q \in \Delta^{C-1}$, objective trade-off $\mu \ge 0$, optional tail emphasis $\nu_c \ge 0$, action cost $d_c(a_c)$ (default $q_c k$, or empirically measured per-class / per-$(c, k)$ costs via `cost` / `cost_k`), and total budget $B \ge 0$, `solve_pv_mfaps_dp` solves:

$$
\min_{a_1, \dots, a_C \in \mathcal{A}} \sum_{c=1}^{C} \left(\frac{\mu}{C} + \nu_c\right) U_c(a_c)
\quad \text{subject to} \quad
\sum_{c=1}^{C} d_c(a_c) \le B
$$

with optional hard constraints on average risk (`macro_cap`, $\tau_{\mathrm{macro}}$) and protected tail classes $\mathcal{T}$ (`tail_cap`, $\tau_{\mathrm{tail}}$):

$$
\frac{1}{C}\sum_{c=1}^{C} U_c(a_c) \le \tau_{\mathrm{macro}}, \qquad \max_{c \in \mathcal{T}} U_c(a_c) \le \tau_{\mathrm{tail}}
$$

Cost discretization uses conservative rounding at integer scale $S$ (`budget_scale`, default `1000`):

$$
\tilde{d}_c(a_c) = \left\lceil \max\!\left(0, d_c(a_c)\right) \cdot S \right\rceil, \qquad B_I = \left\lfloor B \cdot S \right\rfloor
$$

For worst-case tail protection, `solve_minimax_dp` enumerates sorted candidate caps $\tau_{\mathrm{tail}}$ over $\mathcal{T}$ and returns the first feasible quantized-budget solution, breaking ties by the weighted objective.

### 4. Fused Execution and Shared Loss Contract

Instead of invoking the encoder separately for native and reference branches, `FusedExecutor` computes features once per batch and reuses them across readouts:

$$
H = \mathrm{Encoder}(X), \qquad Z_{\mathrm{native}} = W_t H, \qquad Z_{\mathrm{ref}} = \widetilde{W}_t H
$$

preserving $\text{logical actions}_{\mathrm{Fused}} = \text{logical actions}_{\mathrm{Legacy}}$ while reducing physical encoder forwards. Both branches should share the same long-tail classification loss so that $e_t$ isolates readout refinement rather than objective shift. [`losses.py`](src/pv_mfaps_plugin/losses.py) provides:

$$
\mathcal{L}_{\mathrm{BS}}(z, y) = \mathrm{CE}\!\left(z + \log \max(n, 1),\; y\right), \qquad \mathcal{L}_{\mathrm{LA}}(z, y; \tau) = \mathrm{CE}\!\left(z + \tau \log \max(n, 1),\; y\right)
$$

---

## Quickstart

### Installation

```bash
git clone https://github.com/Oookla28/PV-MFAPS-Plugin.git
cd PV-MFAPS-Plugin
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Or install as an editable package:
pip install -e .
```

### Verification Suite (CPU, No Datasets Required)

Run the dependency-light allocator smoke test, the PyTorch executor equivalence check, and the unit test suite:

```bash
# 1. Deterministic 12-class FIT proxy allocation + certificate check
PYTHONPATH=src python scripts/smoke.py

# 2. Toy FusedExecutor contract check (single physical encoder forward)
PYTHONPATH=src python scripts/equivalence_smoke.py

# 3. Unit tests (plan determinism and k=0 => alpha=0 legality)
PYTHONPATH=src pytest -q
```

### CLI: Calibration JSON to Action Plan

Validate the calibration-to-policy pipeline before launching any GPU training job:

```bash
PYTHONPATH=src python scripts/build_action_plan.py \
  --calibration examples/calibration.json \
  --budget 0.50 \
  --k-grid 0,1,2,4 \
  --alpha-grid 0.25 \
  --output artifacts/action_plan.json
```

The command reads only FIT calibration arrays, writes `held_reads: 0` into the output manifest, and does not touch images, checkpoints, or evaluation splits.

---

## Python API

### 1. Build a Certified Action Plan

```python
from pv_mfaps_plugin import build_plan

calibration = {
    "A": [1.0, 1.2, 0.8, 1.4],       # residual scale per class
    "rho": [0.70, 0.80, 0.90, 0.75], # contraction proxy in [0, 1]
    "sigma": [0.10, 0.12, 0.08, 0.15], # batch-variation proxy
    "n": [5, 8, 16, 32],             # FIT calibration support
}

plan = build_plan(
    calibration,
    budget=0.50,
    mu=1.0,
    k_grid=(0, 1, 2, 4),
    alpha_grid=(0.25,),
    xi=1.01,
    budget_scale=1000,
)

print("k:    ", plan.k)
print("alpha:", plan.alpha)
print("cost: ", plan.expected_cost, " / budget:", plan.budget)
print("cert: ", plan.certificate)
```

For worst-case tail-risk minimization or custom per-$(c, k)$ cost matrices (`cost_k`), call `solve_pv_mfaps_dp` or `solve_minimax_dp` directly from `pv_mfaps_plugin.allocator_core`.

### 2. Attach the Fused Execution Hook

```python
from pv_mfaps_plugin import FusedExecutor, trace_summary

executor = FusedExecutor(encode=encoder, head=readout, plan=plan)

logits, alpha, trace = executor.forward(images, labels)
# Host trainer computes loss, backward(), and optimizer.step()
print(trace_summary(trace))
```

### 3. Enforce a Shared Long-Tail Loss Contract

```python
from pv_mfaps_plugin import balanced_softmax_loss, logit_adjusted_cross_entropy

loss = balanced_softmax_loss(logits, labels, class_counts)
# or with tunable prior strength tau:
loss = logit_adjusted_cross_entropy(logits, labels, class_counts, tau=1.0)
```

### 4. Aggregate Executed FIT Runs

```bash
PYTHONPATH=src python -m pv_mfaps_plugin.evaluation \
  --run-dir /path/to/run \
  --split fit \
  --output /path/to/fit_summary.json
```

### Host Integration Contract

| Hook | Inputs | Outputs | Host Responsibility |
|---|---|---|---|
| `build_plan` / `solve_pv_mfaps_dp` | FIT calibration arrays, budget, optional cost table | `ActionPlan` + DP certificate | Supply FIT-only calibration, fixed class order, and refresh schedule |
| `FusedExecutor.forward` | Mini-batch `(inputs, target)`, `ActionPlan` | `(logits, alpha, ExecutionTrace)` | Reference-branch refinement, backward pass, optimizer step, checkpointing |
| `balanced_softmax_loss` / `logit_adjusted_cross_entropy` | `(logits, target, class_counts)` | Scalar/elementwise loss tensor | Maintain consistent class-count vector across native and reference heads |
| `pv_mfaps_plugin.evaluation` | Run directory (`matched/*.json`) or freeze manifest | FIT summary JSON / post-freeze HELD delegation | Enforce one-time held-out read protocol and isolated per-seed directories |

---

## Reference Measurements

The figures below are reference measurements from the source **PlantSPD** and **CIFAR-100-LT** integration contracts to illustrate the operating scale of the full system. This standalone repository ships only the plug-in layer and does not redistribute those datasets or checkpoints.

| Benchmark / Contract | Metric / Comparison | Reference Value |
|---|---|---|
| PlantSPD (`PR-PV-MFAPS` vs. matched fixed-$k$) | Macro-F1 / Tail-10 F1 | `0.4841` vs. `0.4553` / `0.2976` vs. `0.2659` |
| PlantSPD (matched execution cost) | Max FLOPs ratio / Max wall-clock ratio | `0.8889` / `0.9974` |
| CIFAR-100-LT (`Stage-TRR-10`, 200 epochs) | Macro-F1 / Tail-10 F1 | `0.4221 ± 0.0064` / `0.2389 ± 0.0110` |
| CIFAR-100-LT (Fused vs. Legacy, 30-epoch pair) | Max state delta / Physical encoder forwards | `4.47 × 10⁻⁸` / `2,580` vs. `54,180` |

---

## Broader Applicability: Geography and AI4S

Although the reference contracts above come from plant pathology (`PlantSPD`) and long-tailed vision (`CIFAR-100-LT`), PV-MFAPS makes no assumptions about image modality, backbone architecture, or label semantics. The plug-in transfers directly to any scientific learning problem that exhibits four structural properties:

1. **Shared encoder with a task readout ($z_\psi \to W_t$):** a foundation model or domain encoder (e.g., geospatial ViT, spectral/point-cloud backbone, molecular GNN, or scientific surrogate) jointly adapted with a classification or regime-prediction head.
2. **Natural long-tailed class or regime support ($n_c \ll N$):** rare classes are not sampling artifacts but intrinsic properties of the physical or natural system, and often carry the highest scientific or operational consequence.
3. **Coupled feedback drift ($e_t, \kappa_t$):** a lagging readout head backpropagates biased gradients into the shared representation for under-represented regimes.
4. **Explicit compute or energy budgets ($B$):** uniform multi-step inner refinement across every class, spatial tile, or simulation regime is prohibitively expensive, requiring budgeted allocation and single-pass feature reuse.

| Scientific Domain | Representative Tasks & Long-Tail Regimes | Direct Mapping to PV-MFAPS Components |
|---|---|---|
| **Geography & Earth Observation (GeoAI)** | Fine-grained land-use/land-cover (LULC) mapping, hyperspectral wetland and mineral classification, geohazard and extreme-event detection (landslides, permafrost thaw slumps, wildfire scars, rare urban anomalies) | `solve_minimax_dp` enforces worst-case risk caps $\tau_{\mathrm{tail}}$ on rare high-consequence terrain/hazard classes; `FusedExecutor` avoids redundant multi-band encoder passes over large satellite tiles; strict FIT/HELD split isolation pairs cleanly with spatial block cross-validation to prevent spatial-autocorrelation leakage |
| **Ecology, Agronomy & Biodiversity** | Taxonomic identification under Zipfian species abundance, invasive species surveillance, crop stress and plant-disease diagnostics (`PlantSPD`) | Classwise $(k_c, \alpha_c)$ plans concentrate inner refinement on rare taxa with high contraction gain while curbing variance inflation $(\sigma_c^2 / n_c)\xi^k$ on extremely small $n_c$ |
| **Biomedical Imaging & Digital Pathology** | Rare histopathology subtypes, orphan-disease screening, single-cell and microscopy phenotyping | Auditable DP certificates (`OPTIMAL_DISCRETE_QUANTIZED_COST`) and `held_reads_max == 0` enforcement support reproducible, leakage-free clinical validation protocols |
| **Astronomy, Materials & Physical Sciences** | Rare astronomical transients and strong-lensing candidates in sky surveys, rare defect phases in electron microscopy, multi-regime PDE/climate surrogates | Custom per-class/per-action risk tables and measured `cost_k` matrices let domain teams allocate limited GPU budgets toward rare physical regimes without altering host physics backbones |

**Transfer boundary:** What transfers out of the box is the calibration-to-policy allocation layer, the single-pass execution trace, and the split-isolation discipline. Each domain still supplies its own domain-valid FIT split (for example, spatially or temporally blocked folds in geography and Earth sciences), class/regime definitions, and host held-out evaluation protocol.

### When to Use PV-MFAPS (and When Not To)

PV-MFAPS is most effective when gradient-feedback mismatch and heterogeneous class dynamics are actual bottlenecks, not as a default wrapper for every classifier.

| Regime | High-Payoff Fit (Use PV-MFAPS) | Low-Payoff Fit (Prefer Simpler Baselines) |
|---|---|---|
| **Training mode** | Joint encoder-readout training or full/partial backbone fine-tuning, where a lagging head $W_t$ distorts $\nabla_{\psi} L$ ($\kappa_t$ is non-trivial) | Frozen backbone with linear probing or pure post-hoc logit calibration ($\nabla_{\psi} L = 0$, so feedback residual $e_t$ vanishes) |
| **Class & regime structure** | Severe support imbalance ($\max_c n_c / \min_c n_c \gg 10$) with heterogeneous contraction $\rho_c$ or residual scale $A_c$ across classes | Balanced datasets or homogeneous $(A_c, \rho_c, \sigma_c, n_c)$, where uniform fixed-$k$ schedules are already near-optimal |
| **Tail-class stability** | Mid/tail classes have enough FIT support $n_c$ for inner steps to reduce $A_c \rho_c^{2k}$ faster than $(\sigma_c^2 / n_c)\xi^k$ grows | Extreme 1-to-2-shot regimes with high variance $\sigma_c$, where the variance term dominates even at $k=1$ (prefer metric/prototype transfer or augmentation first) |
| **Compute profile** | Backbone compute dominates readout compute ($\mathrm{FLOPs}_{\mathrm{Encoder}} \gg \mathrm{FLOPs}_{W_t}$), such as ViTs, ResNet-50+, or geospatial/spectral foundation models, under an explicit budget $B$ | I/O-bound pipelines or tiny encoders where data loading and host-device synchronization dominate step latency |
| **Risk & audit needs** | Tail recall carries high operational cost (`solve_minimax_dp`, $\nu_c > 0$) or strict leakage/equivalence auditing (`held_reads_max == 0`, dual counters) is required | Exploratory prototyping where neither budget matching nor formal split-freeze certificates are needed |

**Three-step pre-integration check:** Before wiring PV-MFAPS into a host trainer, verify fit in three quick checks:

1. **Check feedback discrepancy:** Estimate $\kappa_t$ on a FIT batch between $W_t$ and a short-step reference $\widetilde{W}_t$. If $\kappa_t$ stays negligible throughout training, readout lag is not the primary bottleneck.
2. **Check plan non-degeneracy:** Run `scripts/build_action_plan.py` on your FIT calibration JSON across candidate budgets. If `plan.k` collapses to all zeros or a uniform vector, inspect budget scaling or class heterogeneity before proceeding.
3. **Check encoder dominance:** Profile encoder forward/backward time relative to data loading and head computation. `FusedExecutor` yields the clearest wall-clock gains when encoder compute dominates each step.

---

## Scope, Limitations, and Diagnostics to Check First

- **Non-monotonicity in $k$:** Adding inner steps does not guarantee lower proxy risk. When support $n_c$ is small, the stability term $(\sigma_c^2 / n_c)\xi^k$ can dominate the contraction term $A_c \rho_c^{2k}$.
- **Scope of $\kappa_t$:** $\kappa_t$ diagnoses gradient feedback mismatch along a training trajectory; it is not a substitute for validation accuracy or a statistical generalization guarantee.
- **Scope of the DP certificate:** `OPTIMAL_DISCRETE_QUANTIZED_COST` certifies exact optimality with respect to the supplied risk table, discrete action grid, and conservatively quantized costs, not continuous KKT optimality or population-level optimality.
- **FLOPs vs. wall-clock:** Lower theoretical FLOPs or fewer encoder forwards do not linearly translate to wall-clock speedups when data loading, host–device synchronization, or small-kernel launch overhead dominate. Time GPU paths with explicit CUDA synchronization.
- **Equivalence hygiene:** Legacy vs. Fused comparisons require identical initial model weights, optimizer states, data order, and RNG seeds across independent runs.

---

## Repository Layout

```text
PV-MFAPS-Plugin/
├── README.md
├── LICENSE
├── CITATION.cff
├── pyproject.toml
├── requirements.txt
├── configs/
│   └── plugin.yaml                 # Reference hyperparameters (k_grid, alpha_grid, xi, seeds)
├── docs/
│   ├── architecture_supplied.png   # Overview figure
│   └── derivation.md               # Step-by-step mathematical derivation & worked example
├── examples/
│   └── calibration.json            # Minimal 4-class FIT calibration fixture
├── scripts/
│   ├── build_action_plan.py        # CLI: calibration JSON -> certified action plan
│   ├── equivalence_smoke.py        # PyTorch FusedExecutor contract smoke
│   └── smoke.py                    # Dependency-light 12-class allocator smoke
├── src/pv_mfaps_plugin/
│   ├── __init__.py
│   ├── allocator_core.py           # Pareto-frontier DP & tail-minimax solver
│   ├── evaluation.py               # Split-isolated FIT aggregator & HELD handoff
│   ├── fused.py                    # FusedExecutor & dual-counter ExecutionTrace
│   ├── losses.py                   # Balanced Softmax & Logit-Adjusted CE
│   └── policy.py                   # ActionPlan builder, legality checks & JSON I/O
└── tests/
    └── test_allocator.py           # Determinism and legality unit tests
```

---

## Reproducibility

- **Runtime:** Python 3.10+, NumPy 1.24+, PyTorch 2.x. All allocator checks and smoke scripts run on CPU; the source training benchmarks used NVIDIA CUDA GPUs.
- **Host manifest checklist:** A reproducible host run should record random seeds (`configs/plugin.yaml` defaults: `3407, 3408, 3409`), fixed class ordering, FIT calibration source hashes, action grid, budget scale, measured cost model, solver certificate, and frozen checkpoint hashes.

---

## Citation

If you use **PV-MFAPS Plugin** in your research, please cite this repository via [`CITATION.cff`](CITATION.cff):

```bibtex
@software{oookla28_2026_pv_mfaps_plugin,
  author       = {Oookla28},
  title        = {{PV-MFAPS Plugin}: Feedback-Aware Finite-Action Precision Allocation for Long-Tailed Training},
  version      = {0.1.0},
  year         = {2026},
  url          = {https://github.com/Oookla28/PV-MFAPS-Plugin},
  license      = {MIT}
}
```

## License

Released under the [MIT License](LICENSE). Third-party dataset and pretrained-weight licenses remain those of their respective providers.

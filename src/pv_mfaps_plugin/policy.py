"""Host-facing policy builder and serialization layer for PV-MFAPS.

Converts FIT-only calibration arrays into an immutable, JSON-serializable
``ActionPlan`` backed by an exact Pareto-frontier DP certificate. Keeping
calibration, discrete allocation, and execution separate allows host trainers
to swap any layer independently.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .allocator_core import solve_pv_mfaps_dp


@dataclass(frozen=True)
class Action:
    """Discrete per-class action pair (inner steps ``k``, mixing weight ``alpha``)."""

    k: int
    alpha: float


@dataclass(frozen=True)
class ActionPlan:
    """Certified classwise action plan returned by ``build_plan``."""

    k: tuple[int, ...]
    alpha: tuple[float, ...]
    budget: float
    expected_cost: float
    objective: float
    certificate: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the action plan and its solver certificate to a plain dict."""
        return asdict(self)


def _array(calibration: Mapping[str, Any], name: str) -> np.ndarray:
    """Extract and validate a one-dimensional float array from a calibration mapping."""
    value = np.asarray(calibration[name], dtype=float)
    if value.ndim != 1:
        raise ValueError(f"calibration[{name!r}] must be one-dimensional")
    return value


def build_plan(
    calibration: Mapping[str, Any],
    *,
    budget: float,
    q: Sequence[float] | None = None,
    mu: float = 1.0,
    nu: Sequence[float] | None = None,
    k_grid: Sequence[int] = (0, 1, 2, 4),
    alpha_grid: Sequence[float] = (0.25,),
    xi: float = 1.01,
    budget_scale: int = 1000,
    macro_cap: float | None = None,
) -> ActionPlan:
    """Build a certified discrete ``ActionPlan`` from FIT-only calibration arrays.

    Args:
        calibration: Mapping containing 1D arrays ``A``, ``rho``, ``sigma``,
            and ``n`` aligned to one fixed class ordering.
        budget: Total allowed expected action cost.
        q: Optional class weights (defaults to uniform ``1 / C``).
        mu: Nonnegative macro-risk weight.
        nu: Optional nonnegative per-class tail emphasis vector.
        k_grid: Candidate nonnegative integer inner-step counts.
        alpha_grid: Candidate reference-feedback mixing weights for ``k > 0``.
        xi: Positive per-step stability growth factor.
        budget_scale: Integer quantization scale for conservative cost rounding.
        macro_cap: Optional upper bound on mean unweighted proxy risk.

    Returns:
        An immutable ``ActionPlan`` satisfying ``k_c == 0 => alpha_c == 0.0``.
    """
    A = _array(calibration, "A")
    rho = _array(calibration, "rho")
    sigma = _array(calibration, "sigma")
    n = _array(calibration, "n")
    C = len(A)
    if not (len(rho) == len(sigma) == len(n) == C):
        raise ValueError("A, rho, sigma, and n must have equal lengths")
    if q is None:
        qv = np.full(C, 1.0 / C)
    else:
        qv = np.asarray(q, dtype=float)
        if qv.shape != (C,):
            raise ValueError("q must have one entry per class")
    result = solve_pv_mfaps_dp(
        A=A,
        rho=rho,
        sigma=sigma,
        n=n,
        mu=mu,
        nu=nu,
        q=qv,
        budget=float(budget),
        k_grid=k_grid,
        alpha_grid=alpha_grid,
        xi=xi,
        macro_cap=macro_cap,
        budget_scale=budget_scale,
        return_frontier_stats=True,
    )
    k = tuple(int(v) for v in result["k"])
    alpha = tuple(float(v) for v in result["alpha"])
    if any(kc == 0 and ac != 0.0 for kc, ac in zip(k, alpha)):
        raise RuntimeError("invalid action plan: k=0 must imply alpha=0")
    return ActionPlan(
        k=k,
        alpha=alpha,
        budget=float(budget),
        expected_cost=float(result["certificate"]["actual_cost"]),
        objective=float(result["certificate"]["objective"]),
        certificate={
            "solver": "finite-action Pareto-frontier DP",
            "quantised_budget_scale": int(budget_scale),
            "k_grid": [int(v) for v in k_grid],
            "alpha_grid": [float(v) for v in alpha_grid],
            "xi": float(xi),
            "frontier_stats": result.get("diagnostics", {}),
            "scope": "FIT calibration proxy",
        },
    )


def plan_from_json(path: str, **kwargs: Any) -> ActionPlan:
    """Load a FIT calibration JSON file and solve its discrete ``ActionPlan``."""
    import json
    from pathlib import Path

    payload = json.loads(Path(path).read_text())
    return build_plan(payload, **kwargs)

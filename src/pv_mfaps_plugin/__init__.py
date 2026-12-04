"""Public API for the PV-MFAPS long-tailed allocation and execution plug-in."""
from .policy import Action, ActionPlan, build_plan, plan_from_json
from .fused import ExecutionTrace, FusedExecutor, trace_summary
from .losses import balanced_softmax_loss, logit_adjusted_cross_entropy

__all__ = [
    "Action",
    "ActionPlan",
    "build_plan",
    "plan_from_json",
    "ExecutionTrace",
    "FusedExecutor",
    "trace_summary",
    "balanced_softmax_loss",
    "logit_adjusted_cross_entropy",
]

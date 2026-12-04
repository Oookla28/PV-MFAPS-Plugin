"""Single-pass execution hooks and dual-counter tracing for host trainers.

``FusedExecutor`` computes one shared encoder activation per mini-batch and
looks up per-sample mixing weights from an ``ActionPlan``. Separating logical
policy counters from physical encoder counters allows host trainers to audit
Legacy vs. Fused equivalence without altering optimizer semantics.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import torch

from .policy import ActionPlan


@dataclass
class ExecutionTrace:
    """Dual-counter trace separating logical policy work from physical encoder work."""

    logical_native: int = 0
    logical_reference: int = 0
    logical_solver_steps: int = 0
    physical_encoder_forwards: int = 0
    physical_encoder_backwards: int = 0
    extras: dict[str, Any] = field(default_factory=dict)


class FusedExecutor:
    """Apply a classwise ``ActionPlan`` while reusing one encoder forward per batch."""

    def __init__(
        self,
        encode: Callable[[torch.Tensor], torch.Tensor],
        head: Callable[[torch.Tensor], torch.Tensor],
        plan: ActionPlan,
    ) -> None:
        self.encode = encode
        self.head = head
        self.plan = plan
        self.trace = ExecutionTrace()

    def forward(
        self,
        inputs: torch.Tensor,
        target: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, ExecutionTrace]:
        """Run one shared encoder forward and resolve per-sample mixing weights.

        Args:
            inputs: Mini-batch input tensor passed to ``self.encode``.
            target: Class-index tensor aligned with ``self.plan`` class order.

        Returns:
            Tuple ``(logits, alpha, trace)`` where ``alpha`` holds the
            per-sample reference-feedback mixing coefficient.
        """
        features = self.encode(inputs)
        self.trace.physical_encoder_forwards += 1
        logits = self.head(features)
        self.trace.logical_native += 1
        selected_alpha = torch.as_tensor(self.plan.alpha, device=target.device)
        alpha = selected_alpha[target]
        self.trace.logical_reference += int(torch.count_nonzero(alpha).item())
        # Placeholder increment; host trainers record inner-loop solver steps
        # here when wiring a multi-step reference head refinement.
        self.trace.logical_solver_steps += int(alpha.sum().item() * 0)
        return logits, alpha, self.trace


def trace_summary(trace: ExecutionTrace) -> Mapping[str, Any]:
    """Flatten an ``ExecutionTrace`` and its ``extras`` into a manifest-ready dict."""
    return {
        "logical_native": trace.logical_native,
        "logical_reference": trace.logical_reference,
        "logical_solver_steps": trace.logical_solver_steps,
        "physical_encoder_forwards": trace.physical_encoder_forwards,
        "physical_encoder_backwards": trace.physical_encoder_backwards,
        **trace.extras,
    }

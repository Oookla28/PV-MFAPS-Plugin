"""Shared long-tail classification losses for native and reference readout branches.

Native and reference heads must evaluate the same loss contract so that the
feedback residual isolates readout adaptation rather than objective shift.
"""
from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F


def balanced_softmax_loss(
    logits: Tensor,
    target: Tensor,
    counts: Tensor,
    reduction: str = "mean",
) -> Tensor:
    """Compute Balanced Softmax cross-entropy: ``CE(logits + log(max(counts, 1)), target)``.

    Args:
        logits: Unnormalized class scores of shape ``[batch, num_classes]``.
        target: Ground-truth class indices of shape ``[batch]``.
        counts: Per-class sample counts of shape ``[num_classes]`` (clamped to ``>= 1``).
        reduction: Reduction mode passed to ``torch.nn.functional.cross_entropy``.
    """
    if logits.ndim != 2 or counts.ndim != 1 or logits.shape[1] != counts.numel():
        raise ValueError("logits must be [batch, classes] and counts must match classes")
    log_prior = counts.to(device=logits.device, dtype=logits.dtype).clamp_min(1).log()
    return F.cross_entropy(logits + log_prior.unsqueeze(0), target, reduction=reduction)


def logit_adjusted_cross_entropy(
    logits: Tensor,
    target: Tensor,
    counts: Tensor,
    tau: float = 1.0,
    reduction: str = "mean",
) -> Tensor:
    """Compute Logit-Adjusted cross-entropy: ``CE(logits + tau * log(max(counts, 1)), target)``.

    Args:
        logits: Unnormalized class scores of shape ``[batch, num_classes]``.
        target: Ground-truth class indices of shape ``[batch]``.
        counts: Per-class sample counts of shape ``[num_classes]`` (clamped to ``>= 1``).
        tau: Prior-adjustment strength (``tau = 1.0`` matches Balanced Softmax).
        reduction: Reduction mode passed to ``torch.nn.functional.cross_entropy``.
    """
    if logits.ndim != 2 or counts.ndim != 1 or logits.shape[1] != counts.numel():
        raise ValueError("logits must be [batch, classes] and counts must match classes")
    prior = counts.to(device=logits.device, dtype=logits.dtype).clamp_min(1)
    return F.cross_entropy(logits + float(tau) * prior.log().unsqueeze(0), target, reduction=reduction)

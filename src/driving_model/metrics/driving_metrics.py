"""Metrics for discrete future-action prediction."""
from __future__ import annotations

import math

import torch
from torch import Tensor


def predictive_perplexity(logits: Tensor, targets: Tensor) -> float:
    """Compute exp(mean negative log-likelihood) over valid labels."""
    if logits.ndim != 3 or logits.shape[-1] != 4:
        raise ValueError("logits must have shape [B, T, 4]")
    if targets.shape != logits.shape[:2]:
        raise ValueError("targets must have shape [B, T]")

    flat_targets = targets.long().reshape(-1)
    valid = flat_targets >= 0
    if not torch.any(valid):
        raise ValueError("No valid targets available for perplexity")
    log_probs = torch.log_softmax(logits.reshape(-1, 4), dim=-1)
    nll = -log_probs[valid, flat_targets[valid]]
    return math.exp(float(nll.mean().item()))


def action_accuracy(logits: Tensor, targets: Tensor) -> float:
    """Compute top-1 accuracy over labels >= 0."""
    if logits.ndim != 3 or logits.shape[-1] != 4:
        raise ValueError("logits must have shape [B, T, 4]")
    if targets.shape != logits.shape[:2]:
        raise ValueError("targets must have shape [B, T]")

    flat_targets = targets.long().reshape(-1)
    valid = flat_targets >= 0
    if not torch.any(valid):
        raise ValueError("No valid targets available for accuracy")
    predictions = logits.reshape(-1, 4).argmax(dim=-1)
    return float((predictions[valid] == flat_targets[valid]).float().mean().item())

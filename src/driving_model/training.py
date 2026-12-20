"""Training and evaluation utilities for privileged FCN-LSTM experiments."""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from .losses.privileged_training_loss import PrivilegedTrainingLoss


def collate_clips(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Stack fixed-length clips; fail clearly rather than silently padding time.

    The initial reproduction protocol uses 108-frame clips and a fixed number
    of privileged segmentation pairs. Variable-length batching is intentionally
    deferred until a verified BDDV manifest establishes its requirements.
    """
    if not samples:
        raise ValueError("Cannot collate an empty batch")

    frame_counts = {int(sample["video"].shape[0]) for sample in samples}
    if len(frame_counts) != 1:
        raise ValueError(
            "All clips in a batch must have the same frame count; "
            "the initial training pipeline expects fixed-length clips"
        )

    if any("segmentation_images" not in sample or "segmentation_masks" not in sample
           for sample in samples):
        raise ValueError(
            "Privileged training requires segmentation_images and segmentation_masks "
            "for every clip in the batch"
        )

    pair_counts = {int(sample["segmentation_images"].shape[0]) for sample in samples}
    mask_counts = {int(sample["segmentation_masks"].shape[0]) for sample in samples}
    if len(pair_counts) != 1 or pair_counts != mask_counts:
        raise ValueError("All clips must have the same number of paired segmentation samples")

    return {
        "video": torch.stack([sample["video"] for sample in samples]),
        "motion_labels": torch.stack([sample["motion_labels"] for sample in samples]),
        "segmentation_images": torch.stack(
            [sample["segmentation_images"] for sample in samples]
        ),
        "segmentation_masks": torch.stack(
            [sample["segmentation_masks"] for sample in samples]
        ),
        "clip_id": [str(sample["clip_id"]) for sample in samples],
    }


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: PrivilegedTrainingLoss,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    gradient_clip_norm: float,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)

    total_loss_sum = 0.0
    motion_loss_sum = 0.0
    segmentation_loss_sum = 0.0
    sample_count = 0
    nll_sum = 0.0
    valid_count = 0
    correct_count = 0

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in loader:
            video = batch["video"].to(device, non_blocking=True)
            motion_targets = batch["motion_labels"].to(device, non_blocking=True)
            segmentation_images = batch["segmentation_images"].to(
                device, non_blocking=True
            )
            segmentation_masks = batch["segmentation_masks"].to(
                device, non_blocking=True
            )

            if training:
                optimizer.zero_grad(set_to_none=True)

            motion_logits, segmentation_logits = model.forward_privileged(
                video, segmentation_images=segmentation_images
            )
            if segmentation_logits is None:
                raise RuntimeError("Privileged model did not return segmentation logits")

            loss, components = criterion(
                motion_logits,
                motion_targets,
                segmentation_logits,
                segmentation_masks,
            )

            if training:
                loss.backward()
                clip_grad_norm_(model.parameters(), max_norm=gradient_clip_norm)
                optimizer.step()

            batch_size = int(video.shape[0])
            total_loss_sum += float(components["total_loss"].item()) * batch_size
            motion_loss_sum += float(components["motion_loss"].item()) * batch_size
            segmentation_loss_sum += (
                float(components["segmentation_loss"].item()) * batch_size
            )
            sample_count += batch_size

            flat_targets = motion_targets.reshape(-1)
            valid = flat_targets >= 0
            if torch.any(valid):
                flat_logits = motion_logits.reshape(-1, 4)
                log_probs = torch.log_softmax(flat_logits, dim=-1)
                nll_sum += float(
                    -log_probs[valid, flat_targets[valid]].sum().item()
                )
                predictions = flat_logits.argmax(dim=-1)
                correct_count += int((predictions[valid] == flat_targets[valid]).sum().item())
                valid_count += int(valid.sum().item())

    if sample_count == 0 or valid_count == 0:
        raise ValueError("The data loader produced no valid training/evaluation samples")

    return {
        "loss": total_loss_sum / sample_count,
        "motion_loss": motion_loss_sum / sample_count,
        "segmentation_loss": segmentation_loss_sum / sample_count,
        "accuracy": correct_count / valid_count,
        "predictive_perplexity": math.exp(nll_sum / valid_count),
    }


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: PrivilegedTrainingLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    gradient_clip_norm: float = 10.0,
) -> dict[str, float]:
    """Run one training epoch and update model parameters."""
    if gradient_clip_norm <= 0:
        raise ValueError("gradient_clip_norm must be positive")
    return _run_epoch(
        model, loader, criterion, device, optimizer, gradient_clip_norm
    )


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: PrivilegedTrainingLoss,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate without gradient tracking or parameter updates."""
    return _run_epoch(model, loader, criterion, device, None, 0.0)

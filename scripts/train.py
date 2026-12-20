#!/usr/bin/env python3
"""Train the privileged discrete FCN-LSTM model from JSONL manifests."""
from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from driving_model.datasets.clip_manifest import ClipManifestDataset
from driving_model.losses.privileged_training_loss import PrivilegedTrainingLoss
from driving_model.models.privileged_fcn_lstm import PrivilegedFCNLSTM
from driving_model.training import collate_clips, evaluate, train_one_epoch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/baseline.yaml"))
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def require_value(mapping: dict[str, Any], key: str) -> Any:
    value = mapping.get(key)
    if value is None or value == "TODO":
        raise ValueError(f"Configuration value {key!r} must be set before training")
    return value


def main() -> None:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    seed = int(config.get("seed", 42))
    set_seed(seed)

    data_cfg = config["data"]
    model_cfg = config["model"]
    training_cfg = config["training"]
    loss_cfg = config["loss"]

    input_size = int(model_cfg.get("input_size", 228))
    image_size = (input_size, input_size)
    segmentation_count = int(model_cfg.get("segmentation_images_per_clip", 10))

    train_dataset = ClipManifestDataset(
        args.train_manifest,
        image_size=image_size,
        segmentation_images_per_clip=segmentation_count,
    )
    validation_dataset = ClipManifestDataset(
        args.validation_manifest,
        image_size=image_size,
        segmentation_images_per_clip=segmentation_count,
    )

    batch_size = int(training_cfg["batch_size"])
    num_workers = int(training_cfg.get("num_workers", 0))
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_clips,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_clips,
    )

    device = resolve_device(args.device or str(training_cfg.get("device", "auto")))
    model = PrivilegedFCNLSTM(
        num_segmentation_classes=int(model_cfg.get("num_segmentation_classes", 19)),
        ignore_index=int(loss_cfg.get("ignore_index", 255)),
        segmentation_reflection_pad=int(
            model_cfg.get("segmentation_reflection_pad", 86)
        ),
        previous_motion_dim=int(model_cfg.get("previous_motion_dim", 0)),
        hidden_size=int(model_cfg.get("lstm_hidden_size", 64)),
    ).to(device)

    criterion = PrivilegedTrainingLoss(
        ignore_index=int(loss_cfg.get("ignore_index", 255)),
        motion_weight=float(loss_cfg.get("motion_weight", 1.0)),
        segmentation_weight=float(loss_cfg.get("segmentation_weight", 1.0)),
    )

    optimizer_name = str(training_cfg.get("optimizer", "sgd")).lower()
    if optimizer_name != "sgd":
        raise ValueError("This reproduction entry point currently supports SGD only")
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=float(training_cfg["learning_rate"]),
        momentum=float(training_cfg["momentum"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=float(training_cfg.get("learning_rate_plateau_factor", 0.5)),
        patience=int(training_cfg.get("scheduler_patience", 2)),
    )

    epochs = int(args.epochs or require_value(training_cfg, "epochs"))
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    clip_norm = float(training_cfg["gradient_clip_norm"])
    output_dir = args.output_dir or Path(training_cfg.get("output_dir", "runs/baseline"))
    output_dir.mkdir(parents=True, exist_ok=True)

    best_validation_loss = float("inf")
    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device, clip_norm
        )
        validation_metrics = evaluate(
            model, validation_loader, criterion, device
        )
        scheduler.step(validation_metrics["loss"])

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "train_metrics": train_metrics,
            "validation_metrics": validation_metrics,
            "config": config,
            "seed": seed,
        }
        torch.save(checkpoint, output_dir / "last.pt")
        if validation_metrics["loss"] < best_validation_loss:
            best_validation_loss = validation_metrics["loss"]
            torch.save(checkpoint, output_dir / "best.pt")

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"epoch={epoch:03d}/{epochs} lr={current_lr:.7g} "
            f"train_loss={train_metrics['loss']:.5f} "
            f"val_loss={validation_metrics['loss']:.5f} "
            f"val_accuracy={validation_metrics['accuracy']:.4f} "
            f"val_ppl={validation_metrics['predictive_perplexity']:.4f}"
        )


if __name__ == "__main__":
    main()

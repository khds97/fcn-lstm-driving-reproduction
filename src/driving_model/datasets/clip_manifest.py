"""Manifest-backed dataset for FCN-LSTM clips and privileged segmentation samples.

Each JSONL record describes one video clip. Paths are relative to the manifest
file unless absolute. The manifest keeps video/motion alignment and image/mask
pairing explicit instead of guessing filenames from an unavailable dataset dump.
"""
from __future__ import annotations
from driving_model.datasets.action_labels import generate_action_labels
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import torch.nn.functional as F


class ClipManifestDataset(Dataset):
    """Load video clips and optional privileged segmentation pairs from JSONL.

    Required record fields:
      video_frames: list[str]
      motion_labels: list[int] (one label per video frame; classes 0..3)

    Optional paired fields:
      segmentation_images: list[str]
      segmentation_masks: list[str]

    Images are returned as float tensors in RGB [0, 255], matching the visual
    encoder's expected input convention. Masks retain integer class IDs.
    """

    def __init__(
        self,
        manifest: str | Path,
        image_size: tuple[int, int] = (228, 228),
        segmentation_images_per_clip: int | None = 10,
    ) -> None:
        self.manifest = Path(manifest).expanduser().resolve()
        self.root = self.manifest.parent
        self.image_size = image_size
        self.segmentation_images_per_clip = segmentation_images_per_clip
        if not self.manifest.is_file():
            raise FileNotFoundError(self.manifest)

        self.records: list[dict[str, Any]] = []
        with self.manifest.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON on line {line_number}") from exc
                self._validate_record(record, line_number)
                self.records.append(record)
        if not self.records:
            raise ValueError(f"No records found in {self.manifest}")

    def _validate_record(self, record: dict[str, Any], line_number: int) -> None:
        frames = record.get("video_frames")
        labels = record.get("motion_labels")
        velocity = record.get("velocity")

        if labels is not None:
            if not isinstance(labels, list) or len(labels) != len(frames):
                raise ValueError(
                    f"Line {line_number}: motion_labels must match video_frames"
                )
            if any(
                not isinstance(label, int) or label not in range(4)
                for label in labels
            ):
                raise ValueError(
                    f"Line {line_number}: motion labels must be integer classes 0..3"
                )
        else:
            if not isinstance(velocity, list) or len(velocity) != len(frames):
                raise ValueError(
                    f"Line {line_number}: provide motion_labels or aligned velocity"
                )
            try:
                velocity_array = np.asarray(velocity, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Line {line_number}: velocity must contain numeric [vx, vy] pairs"
                ) from exc

            if velocity_array.shape != (len(frames), 2):
                raise ValueError(
                    f"Line {line_number}: velocity must have shape [frames, 2]"
                )
            if not np.isfinite(velocity_array).all():
                raise ValueError(
                    f"Line {line_number}: velocity must contain finite values"
                )
        if not isinstance(frames, list) or not frames:
            raise ValueError(f"Line {line_number}: video_frames must be a non-empty list")
        if not isinstance(labels, list) or len(labels) != len(frames):
            raise ValueError(f"Line {line_number}: motion_labels must match video_frames")
        if any(not isinstance(label, int) or label not in range(4) for label in labels):
            raise ValueError(f"Line {line_number}: motion labels must be integer classes 0..3")

        seg_images = record.get("segmentation_images", [])
        seg_masks = record.get("segmentation_masks", [])
        if len(seg_images) != len(seg_masks):
            raise ValueError(f"Line {line_number}: segmentation image/mask counts differ")
        if self.segmentation_images_per_clip is not None and seg_images:
            if len(seg_images) != self.segmentation_images_per_clip:
                raise ValueError(
                    f"Line {line_number}: expected {self.segmentation_images_per_clip} "
                    f"segmentation pairs, got {len(seg_images)}"
                )
        if bool(seg_images) != bool(seg_masks):
            raise ValueError(f"Line {line_number}: segmentation images and masks must be paired")

    def _resolve(self, value: str) -> Path:
        path = Path(value).expanduser()
        return path if path.is_absolute() else self.root / path

    def _load_rgb(self, value: str) -> torch.Tensor:
        path = self._resolve(value)
        with Image.open(path) as image:
            image = image.convert("RGB").resize(
                (self.image_size[1], self.image_size[0]), Image.Resampling.BILINEAR
            )
            array = np.asarray(image, dtype=np.uint8).copy()
        return torch.from_numpy(array).permute(2, 0, 1).float()

    def _load_mask(self, value: str) -> torch.Tensor:
        path = self._resolve(value)
        with Image.open(path) as image:
            # Do not convert to RGB/L: palette/index values are class IDs.
            image = image.resize(
                (self.image_size[1], self.image_size[0]), Image.Resampling.NEAREST
            )
            array = np.asarray(image).copy()
        if array.ndim == 3:
            if array.shape[2] != 1:
                raise ValueError(
                    f"Mask {path} is not a single-channel class-index mask; "
                    "palette/RGB color mapping must be resolved explicitly."
                )
            array = array[..., 0]
        if not np.issubdtype(array.dtype, np.integer):
            raise ValueError(f"Mask {path} must contain integer class IDs")
        return torch.from_numpy(array.astype(np.int64, copy=False))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        record = self.records[index]
        video = torch.stack([self._load_rgb(path) for path in record["video_frames"]])
        if "motion_labels" in record:
            labels = torch.tensor(record["motion_labels"], dtype=torch.long)
        else:
            labels = torch.from_numpy(
                generate_action_labels(
                    np.asarray(record["velocity"], dtype=np.float64)
                )
            ).long()
        item: dict[str, torch.Tensor | str] = {
            "video": video,
            "motion_labels": labels,
            "clip_id": str(record.get("clip_id", index)),
        }

        seg_images = record.get("segmentation_images", [])
        seg_masks = record.get("segmentation_masks", [])
        if seg_images:
            item["segmentation_images"] = torch.stack(
                [self._load_rgb(path) for path in seg_images]
            )
            item["segmentation_masks"] = torch.stack(
                [self._load_mask(path) for path in seg_masks]
            )
        return item

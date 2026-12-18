import json

import numpy as np
import pytest
import torch
from PIL import Image

from driving_model.datasets.clip_manifest import ClipManifestDataset


def _write_rgb(path, value):
    Image.fromarray(np.full((12, 16, 3), value, dtype=np.uint8), mode="RGB").save(path)


def _write_mask(path, value):
    Image.fromarray(np.full((12, 16), value, dtype=np.uint8), mode="L").save(path)


def test_manifest_loads_aligned_video_labels_and_privileged_pairs(tmp_path):
    _write_rgb(tmp_path / "frame0.jpg", 10)
    _write_rgb(tmp_path / "frame1.jpg", 20)
    _write_rgb(tmp_path / "seg.jpg", 30)
    _write_mask(tmp_path / "mask.png", 7)
    record = {
        "clip_id": "clip-a",
        "video_frames": ["frame0.jpg", "frame1.jpg"],
        "motion_labels": [0, 2],
        "segmentation_images": ["seg.jpg"],
        "segmentation_masks": ["mask.png"],
    }
    manifest = tmp_path / "train.jsonl"
    manifest.write_text(json.dumps(record) + "\n", encoding="utf-8")

    dataset = ClipManifestDataset(manifest, image_size=(8, 8), segmentation_images_per_clip=1)
    sample = dataset[0]

    assert sample["video"].shape == (2, 3, 8, 8)
    assert sample["motion_labels"].tolist() == [0, 2]
    assert sample["segmentation_images"].shape == (1, 3, 8, 8)
    assert sample["segmentation_masks"].shape == (1, 8, 8)
    assert torch.all(sample["segmentation_masks"] == 7)
    assert sample["clip_id"] == "clip-a"


def test_manifest_rejects_unaligned_motion_labels(tmp_path):
    _write_rgb(tmp_path / "frame.jpg", 1)
    record = {"video_frames": ["frame.jpg"], "motion_labels": []}
    manifest = tmp_path / "bad.jsonl"
    manifest.write_text(json.dumps(record) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="must match"):
        ClipManifestDataset(manifest)


def test_manifest_rejects_mismatched_segmentation_pairs(tmp_path):
    _write_rgb(tmp_path / "frame.jpg", 1)
    record = {
        "video_frames": ["frame.jpg"],
        "motion_labels": [0],
        "segmentation_images": ["seg.jpg"],
        "segmentation_masks": [],
    }
    manifest = tmp_path / "bad.jsonl"
    manifest.write_text(json.dumps(record) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="counts differ"):
        ClipManifestDataset(manifest)

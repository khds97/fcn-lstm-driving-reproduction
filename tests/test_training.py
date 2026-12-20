import pytest
import torch

from driving_model.training import collate_clips


def _sample(frames=3, segmentation_pairs=2):
    return {
        "video": torch.zeros(frames, 3, 8, 8),
        "motion_labels": torch.zeros(frames, dtype=torch.long),
        "segmentation_images": torch.zeros(segmentation_pairs, 3, 8, 8),
        "segmentation_masks": torch.zeros(segmentation_pairs, 8, 8, dtype=torch.long),
        "clip_id": "sample",
    }


def test_collate_clips_stacks_video_and_privileged_pairs():
    batch = collate_clips([_sample(), _sample()])
    assert batch["video"].shape == (2, 3, 3, 8, 8)
    assert batch["motion_labels"].shape == (2, 3)
    assert batch["segmentation_images"].shape == (2, 2, 3, 8, 8)
    assert batch["segmentation_masks"].shape == (2, 2, 8, 8)
    assert batch["clip_id"] == ["sample", "sample"]


def test_collate_clips_rejects_variable_length_sequences():
    with pytest.raises(ValueError, match="same frame count"):
        collate_clips([_sample(frames=3), _sample(frames=4)])


def test_collate_clips_requires_privileged_pairs():
    sample = _sample()
    del sample["segmentation_images"]
    del sample["segmentation_masks"]
    with pytest.raises(ValueError, match="requires segmentation"):
        collate_clips([sample])

# FCN-LSTM Driving Model Reproduction

A PyTorch reproduction study of "End-to-End Learning of Driving Models from Large-Scale Video Datasets" (Xu et al., CVPR 2017).

> Status: Initial FCN-LSTM, privileged-segmentation branches, and a configurable training entry point implemented. No model results have been reproduced yet.

## Paper

- Authors: Huazhe Xu, Yang Gao, Fisher Yu, Trevor Darrell
- Venue: CVPR 2017
- Paper: https://openaccess.thecvf.com/content_cvpr_2017/papers/Xu_End-To-End_Learning_of_CVPR_2017_paper.pdf
- Original code and dataset reference cited in the paper: https://github.com/gy20073/BDD_Driving_Model/

## Reproduction workflow

The implementation is developed from the CVPR 2017 paper first. The authors' TensorFlow repository is intentionally treated as a later reference for an independent implementation audit, not as the specification used to write the initial PyTorch model.

1. **Paper-first implementation:** extract the architecture, inputs, targets, losses, preprocessing, and experiment settings from the paper. Record details that the paper does not specify instead of silently treating assumptions as paper facts.
2. **Component validation:** add and run shape, forward-pass, loss, and gradient tests for each model component before attempting full training.
3. **Data and training validation:** verify dataset access, annotations, splits, target generation, and preprocessing; then run a small-batch overfit test before full experiments.
4. **Evaluation:** report metrics with the exact configuration, split, seed, code revision, and command. Compare with paper-reported results only when the evaluation protocol and data are sufficiently comparable.
5. **Original-code audit (after the paper-first implementation):** compare the PyTorch implementation with the authors' TensorFlow code and document any differences. Do not change the paper-derived implementation merely to imitate source-code details without first establishing whether those details are specified by the paper or are implementation choices.

This order keeps three kinds of evidence separate: what the paper reports, what this repository implements, and what the authors' source code does.

## Research objectives

1. Understand the paper's future egomotion prediction problem.
2. Implement the dilated FCN visual encoder and LSTM temporal model.
3. Reproduce motion-distribution prediction and auxiliary semantic-segmentation supervision.
4. Verify the original BDDV dataset, annotations, splits, and preprocessing.
5. Compare results with the paper where a faithful comparison is possible.
6. Run controlled ablations and document limitations.

## Method overview

- Input: monocular driving video and current/previous vehicle-state information.
- Visual encoder: dilated fully convolutional network (FCN).
- Temporal encoder: LSTM.
- Output: a distribution over feasible future vehicle motion (egomotion), not vehicle-specific steering or throttle commands.
- Auxiliary task: semantic segmentation supervision during training under a privileged-learning setup.

Ground-truth segmentation masks are training-time supervision. They are not required as inference inputs.

## Dataset

The target dataset is Berkeley DeepDrive Video (BDDV), introduced by the paper. Do not assume BDDV is interchangeable with BDD100K. Verify data access, formats, sensor streams, segmentation labels, licensing, and split definitions before implementation. See data/README.md.

Raw data, processed datasets, checkpoints, and experiment outputs must not be committed to Git.

## Repository layout

- configs/: experiment configurations
- data/: dataset acquisition and preparation notes
- docs/: paper analysis, architecture, and reproduction log
- scripts/: training and evaluation entry points
- src/driving_model/datasets/: dataset readers and preprocessing
- src/driving_model/models/: visual, temporal, and prediction modules
- src/driving_model/losses/: training objectives
- src/driving_model/metrics/: evaluation metrics
- tests/: automated tests

## Training entry point

Install the project and its dependencies first:

```bash
pip install -e .
```

The initial privileged-training pipeline accepts explicit JSONL manifests:

```bash
python scripts/train.py \
  --config configs/baseline.yaml \
  --train-manifest /path/to/train.jsonl \
  --validation-manifest /path/to/validation.jsonl
```

Each manifest record must contain aligned `video_frames` and `motion_labels` lists, plus paired `segmentation_images` and `segmentation_masks` lists. The initial pipeline expects fixed-length clips (108 frames by default) and a fixed number of segmentation pairs per clip. The actual BDDV manifest parser, official splits, class mapping, and target generation are not included or verified yet. See `docs/implementation-status.md`.

## Reproduction checklist

- [x] Initialize project structure and research scope.
- [ ] Verify original BDDV dataset access and availability.
- [ ] Confirm inputs, targets, labels, coordinate frames, and data splits.
- [x] Add an initial JSONL manifest-backed clip loader; real BDDV parsing and pairing validation remain.
- [x] Implement the initial Dilated-FCN + LSTM(64) discrete-action model and four-class prediction head (architecture code only; pretrained weights not yet loaded).
- [x] Implement initial privileged segmentation branch and equal-weight joint loss (data integration and verification outstanding).
- [x] Add initial shape/objective/metric unit tests (not yet executed in a local checkout).
- [x] Add an initial fixed-length training/validation loop and checkpoint entry point (not yet executed).
- [ ] Run the test suite and a small-batch overfit test.
- [ ] Train and evaluate the baseline.
- [ ] Compare with paper-reported results where the data and evaluation protocol are comparable.
- [ ] Audit the completed paper-first implementation against the authors' original source code and document differences.
- [ ] Run ablation experiments.

## Reproducibility policy

Every reported result should include its configuration, data split, random seed, code revision, and evaluation command. Any deviation from the paper must be explicit.

A run using a substitute dataset is an adaptation or partial reproduction, not an exact reproduction of the original paper. This repository will not claim reproduction success until experiments have been run and verified.

## Current implementation

The initial paper-aligned discrete FCN-LSTM code is in `src/driving_model/models/`:

- `visual_encoder.py`: Dilated AlexNet feature encoder, returning the spatial `drop7` map.
- `temporal_encoder.py`: 64-unit LSTM with optional previous-motion input.
- `motion_head.py`: four action logits (straight, stop, left turn, right turn).
- `fcn_lstm.py`: sequence model returning `[batch, time, 4]` logits.
- `privileged_fcn_lstm.py`: optional BDD segmentation stream with a shared FCN encoder and a 1x1 segmentation head after `drop7`.
- `losses/discrete_action_loss.py`: unweighted four-class cross entropy by default.
- `losses/privileged_training_loss.py`: equally weighted motion and pixel-wise segmentation cross entropy; ignore label 255.
- `metrics/driving_metrics.py`: predictive perplexity and top-1 accuracy.
- `training.py` and `scripts/train.py`: initial fixed-length training and validation pipeline.

This is an initial implementation of the discrete FCN-LSTM motion branch and optional privileged segmentation branch. ImageNet pretrained weights, real BDDV/BDD segmentation manifests and label validation, and end-to-end experiment verification remain outstanding. See `docs/implementation-status.md` and `docs/privileged-training.md`.

## Initial environment

Python and PyTorch will be used. Dependency versions will be refined after checking the original implementation and dataset requirements. See pyproject.toml.

## Citation

    @inproceedings{xu2017endtoenddriving,
      title     = {End-to-End Learning of Driving Models from Large-Scale Video Datasets},
      author    = {Xu, Huazhe and Gao, Yang and Yu, Fisher and Darrell, Trevor},
      booktitle = {Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition},
      year      = {2017}
    }

## License

A repository license will be selected after reviewing third-party code, pretrained weights, and dataset terms. The paper, dataset, and external assets may have separate licenses.

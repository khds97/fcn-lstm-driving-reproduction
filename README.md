# FCN-LSTM Driving Model Reproduction

A PyTorch reproduction study of "End-to-End Learning of Driving Models from Large-Scale Video Datasets" (Xu et al., CVPR 2017).

> Status: Initial FCN-LSTM and privileged-segmentation model branches implemented; no model results have been reproduced yet.

## Paper

- Authors: Huazhe Xu, Yang Gao, Fisher Yu, Trevor Darrell
- Venue: CVPR 2017
- Paper: https://openaccess.thecvf.com/content_cvpr_2017/papers/Xu_End-To-End_Learning_of_CVPR_2017_paper.pdf
- Original code and dataset reference cited in the paper: https://github.com/gy20073/BDD_Driving_Model/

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

## Reproduction checklist

- [x] Initialize project structure and research scope.
- [ ] Verify original BDDV dataset and source-code availability.
- [ ] Confirm inputs, targets, labels, coordinate frames, and data splits.
- [x] Add an initial JSONL manifest-backed clip loader; real BDDV parsing and pairing validation remain.
- [x] Implement the initial Dilated-FCN + LSTM(64) discrete-action model and four-class prediction head (architecture code only; pretrained weights not yet loaded).
- [x] Implement initial privileged segmentation branch and equal-weight joint loss (data integration and verification outstanding).
- [x] Add initial shape/objective/metric unit tests (not yet executed in a local checkout).
- [ ] Run the test suite and a small-batch overfit test.
- [ ] Train and evaluate the baseline.
- [ ] Compare with paper results and document deviations.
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

This is an initial implementation of the discrete FCN-LSTM motion branch and optional privileged segmentation branch. ImageNet pretrained weights, real BDDV/BDD segmentation manifests and label validation, the training loop, and end-to-end experiment verification remain outstanding. See `docs/implementation-status.md` and `docs/privileged-training.md`.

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

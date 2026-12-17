# Architecture specification

This document will contain the implementation-level specification after cross-checking the paper and original code.

## Planned conceptual flow

Video frames -> dilated FCN -> visual features -> temporal fusion / LSTM -> motion distribution.

Previous vehicle state -> temporal fusion / LSTM.

Visual encoder features -> segmentation head (training supervision).

This is a conceptual outline only. Exact feature dimensions, fusion order, recurrent inputs, and output parameterization remain to be verified.

## Planned modules

- datasets/: video, sensor-state, target, and segmentation-label loading.
- models/visual_encoder.py: dilated FCN visual encoder.
- models/temporal_encoder.py: LSTM sequence model.
- models/motion_head.py: future egomotion distribution.
- models/segmentation_head.py: auxiliary pixel-wise prediction.
- losses/: motion and segmentation objectives.
- metrics/: predictive perplexity and accuracy.

## Inference contract

Inference must not require ground-truth segmentation masks. Segmentation supervision is used during training; the learned visual representation is used at inference.

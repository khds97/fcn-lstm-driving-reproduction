# Paper notes

## Citation

Xu, Huazhe, Yang Gao, Fisher Yu, and Trevor Darrell. End-to-End Learning of Driving Models from Large-Scale Video Datasets. CVPR, 2017.

Paper: https://openaccess.thecvf.com/content_cvpr_2017/papers/Xu_End-To-End_Learning_of_CVPR_2017_paper.pdf

## Problem formulation

The paper predicts a distribution over feasible future vehicle egomotion conditioned on visual observations and previous vehicle state. This generic motion representation is intended to avoid learning commands tied to one vehicle's actuator calibration.

This is a future-motion prediction problem. The paper evaluates predictions on held-out sequences; it does not demonstrate a closed-loop vehicle controlled by the learned policy.

## Architecture

- Dilated fully convolutional visual encoder.
- LSTM temporal model.
- Motion prediction output representing a distribution over future motion.
- Semantic segmentation side task used as privileged training supervision.

## Questions to resolve from the paper and original code

- What exact tensor and state representation enters the LSTM at each time step?
- How are previous vehicle state and visual features fused?
- What are the motion targets, coordinate conventions, units, and prediction horizons?
- How are continuous actions discretized and how are bins defined?
- What is the segmentation label source and taxonomy?
- How are segmentation frames aligned with video frames?
- What are the exact loss definitions and weights?
- Which pretrained AlexNet checkpoint and dilated-FCN implementation were used?

Do not fill these gaps by assumption. Record verified decisions in docs/architecture.md.

# Architecture specification

This document separates the paper's general architecture from the exact configuration
used by the original author's continuous data-driven experiment. They must not be
silently treated as identical.

## 1. Paper-level architecture

The paper's FCN-LSTM concept combines:

- A visual encoder that extracts features from each video frame.
- An LSTM that models temporal context.
- A motion prediction head that estimates a distribution over future egomotion.
- An optional semantic-segmentation side task under privileged training.

The model predicts vehicle motion, not vehicle-specific steering or throttle actuation.
Ground-truth segmentation is training supervision in the privileged-learning setup; it
is not required as an inference input.

## 2. Original continuous data-driven configuration

The original `continuous_datadriven_bin` function calls
`common_final_settings_continous` without overriding its default `basenet="32s"`.
That selects the standard `CaffeNet` backbone, not `CaffeNet_dilation8`.

The verified configuration and model path are:

1. **Frame input:** a batch of video sequences, each containing temporally sampled
   frames. The data provider supplies images in sequence order.
2. **Visual preprocessing:** the CaffeNet preprocessing subtracts the BGR mean
   `[104.0069, 116.6687, 122.6789]` and swaps channels as implemented in
   `models/kaffe/network.py`.
3. **CNN feature extraction:** the original `LRCN` path runs the configured image
   network over flattened batch/frame dimensions and reads the `drop7` feature.
4. **Spatial aggregation:** `add_avepool_after_dim_reduction=True` and
   `add_dim_reduction=False` in common settings. The implementation averages the
   spatial dimensions of the CNN feature map to obtain one feature vector per frame.
5. **Temporal model:** a TensorFlow `BasicLSTMCell` with
   `lstm_hidden_units="64"` (one 64-unit layer) processes the sequence.
6. **Motion head:** one linear fully connected layer maps each LSTM output to
   `2 * discretize_n_bins = 362` logits.
7. **Output split:** the first 181 logits represent course-change-rate classes; the
   remaining 181 represent speed classes.

This is an LRCN-style CNN+LSTM path in the original implementation. It is not the
same backbone configuration as the separate `discrete_fcn_lstm` experiment, which
explicitly selects `basenet="8s"` and therefore `CaffeNet_dilation8`.

## 3. Important configuration distinction: segmentation supervision

The shared settings enable privileged segmentation data only when `ptrain=True`.
The original `continuous_datadriven_bin` configuration does not pass that argument,
so it retains the default `ptrain=False`. Therefore, the source configuration by itself
does not activate the segmentation branch or segmentation loss.

The separate `ptrain_1000_FCN` configuration explicitly selects
`basenet="8s"` and `ptrain=True`, which enables `city_data` and the segmentation
network. This is a distinct experiment/configuration, not an automatic part of
`continuous_datadriven_bin`.

The paper discusses FCN-LSTM and privileged segmentation as architectural ideas and
experiments. For reproduction, record the exact selected configuration and do not
combine settings from different original experiments without labeling the change.

## 4. Continuous motion objective

The original `loss_car_loc_xy` function:

- Converts each continuous target pair to discrete course and speed labels.
- Expands each target into a Gaussian-smoothed 181-element soft label
  (`discretize_label_gaussian_sigma=0.5`).
- Applies softmax cross-entropy separately to the course and speed logit slices.
- Uses no class-balance weights when `class_balance_path` is empty.

The two losses are added to TensorFlow's loss collection. The PyTorch reproduction
must verify reduction and total-loss aggregation rather than assume that a framework's
default reduction exactly matches TensorFlow Slim.

At inference, the original code decodes the two predicted distributions using the
data-driven bin definitions. The model output is a distribution, not a direct
regression scalar.

## 5. Input-state caveat

The original provider makes speed vectors available to the model, but
`use_previous_speed_feature` defaults to `False` in `car_stop_model.py`.
The LRCN path appends the speed sequence only when that flag is enabled. The
`continuous_datadriven_bin` config does not explicitly enable it.

This is a configuration/source-code detail that must be reconciled with the paper's
description of conditioning on previous vehicle state before claiming an exact
reproduction. Do not silently append speed features in the PyTorch model.

## 6. PyTorch module mapping

For a faithful implementation of the selected original continuous data-driven
configuration:

- `visual_encoder.py`: CaffeNet-compatible visual backbone and preprocessing.
- `temporal_encoder.py`: one-layer LSTM with hidden size 64.
- `motion_head.py`: linear projection from 64 to 362 logits, split into two
  181-class distributions.
- `losses/motion_loss.py`: two soft-label cross-entropy terms with Gaussian-smoothed
  targets and explicitly verified reduction semantics.
- `datasets/`: synchronized frame/motion sampling and continuous target generation.

A separate FCN-LSTM / privileged-training variant can be added after its exact
configuration and feature-sharing path are specified. It must not be represented as
the same experiment as the default continuous data-driven configuration.

## 7. Original source files inspected

- `config.py`: `continuous_datadriven_bin`, `discrete_fcn_lstm`,
  `ptrain_1000_FCN`, `common_final_settings`.
- `models/car_stop_model.py`: `LRCN`, `motion_tower`,
  `privileged_training`, `loss_car_loc_xy`, `city_loss`.
- `models/kaffe/caffenet_dilation8.py`.
- `models/kaffe/network.py`.
- Paper: https://openaccess.thecvf.com/content_cvpr_2017/papers/Xu_End-To-End_Learning_of_CVPR_2017_paper.pdf
- Original implementation: https://github.com/gy20073/BDD_Driving_Model

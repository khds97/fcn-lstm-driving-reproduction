# Privileged Training

## Paper method

Section 3.5 and Section 5.3 define privileged training as the FCN-LSTM motion model plus a semantic-segmentation side objective.

- The motion task predicts future discrete vehicle action from the driving video sequence.
- The segmentation task predicts pixel-level BDD Segmentation labels.
- The segmentation classifier is attached after the shared FCN's `fc7` representation.
- The segmentation labels are training-only privileged information. They are not model inputs at inference.
- The paper's experiment pairs each BDDV video clip with 10 images from the separate BDD Segmentation dataset.
- The motion-prediction and segmentation losses are weighted equally in the reported experiment.

This is not mediated perception: segmentation predictions are not fed to the LSTM as the motion representation.

## Implementation

### Model

`src/driving_model/models/privileged_fcn_lstm.py`

`PrivilegedFCNLSTM` extends the discrete FCN-LSTM model:

1. Driving video frames are encoded by the dilated AlexNet FCN.
2. Spatially averaged `drop7` features are processed by the 64-unit LSTM.
3. The motion head predicts four discrete action logits.
4. A separate batch of segmentation images is passed through the same visual encoder instance. The original source defaults to 86 pixels of reflection padding for this segmentation stream (`image_preprocess_pad_seg=-1`), while the discrete video stream explicitly uses zero extra padding.
5. A 1x1 convolution after `drop7` predicts semantic class logits for each segmentation image.

The video and segmentation images are separate data streams, but the visual encoder parameters are shared. The implementation defaults to 86-pixel reflection padding for segmentation images to match the original source configuration; this is independently configurable. Inference calls the model with video only and returns motion logits; no segmentation image or mask is needed.

### Loss

`src/driving_model/losses/privileged_training_loss.py`

The objective is:

```
L_total = L_motion + L_segmentation
```

Both terms have weight 1.0 by default, matching the paper's equal weighting.

- `L_motion`: four-class cross entropy.
- `L_segmentation`: pixel-wise cross entropy after nearest-neighbor resizing the ground-truth mask to the `fc7` logits resolution.
- Ignore label: 255, matching the original source implementation.
- Source-style masks shaped `[B, N, H, W, 1]` are supported, as are channel-free `[N, H, W]` and `[B, N, H, W]` masks.

The BDD segmentation palette in the original source defines 19 semantic classes. The model defaults to 19 classes, but the class mapping still needs to be verified against the actual mask files before training.

## Important architecture correction

The original `CaffeNet_dilation8` implementation uses valid padding for `fc6`. The discrete FCN-LSTM configuration sets `image_preprocess_pad=0`. With a 228x228 input:

- conv1: 55x55
- pool1: 27x27
- conv2-conv5: 27x27
- fc6 (6x6 kernel, dilation 4, valid): 7x7
- fc7: 7x7

The PyTorch implementation therefore uses `padding=0` for `fc6`, and the shape test expects `[N, 4096, 7, 7]`. The earlier 27x27 expectation and padded fc6 implementation were incorrect and have been corrected.

## Not yet complete

- The training data loader does not yet pair each BDDV clip with its 10 segmentation images.
- Actual BDD segmentation image/mask paths and class-ID mapping are not yet validated.
- The training loop does not yet calculate and log both loss terms.
- The pretrained ImageNet AlexNet checkpoint has not yet been loaded.
- Tests have been authored but cannot currently be run from the GitHub connector environment; the local checkout attempt failed because GitHub DNS resolution was unavailable.

Do not claim the privileged-training experiment is trained or reproduced until the dataset pairing, pretrained initialization, training loop, and evaluation are verified.

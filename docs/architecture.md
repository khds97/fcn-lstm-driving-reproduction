# Architecture specification

This document distinguishes the paper's proposed FCN-LSTM architecture, the experiments reported in the paper, and the named configurations in the authors' TensorFlow repository. The PyTorch reproduction must be driven by the paper. The original code is evidence for implementation details, but a convenient code configuration is not automatically the paper's canonical architecture.

## 1. Paper's FCN-LSTM architecture

The primary architecture in Section 3.2 and Figure 2(a) is a Dilated FCN visual encoder followed by an LSTM temporal encoder and a motion prediction head.

### Visual encoder

The paper specifies:
- Start from an ImageNet-pretrained AlexNet.
- Remove POOL2 and POOL5.
- Apply dilated convolutions from conv3 through fc7.
- Preserve spatial information in the fully convolutional representation.
- Fine-tune the visual encoder jointly with the temporal network.

This is materially different from the standard CaffeNet classification backbone used by the authors' continuous_datadriven_bin configuration.

### Temporal fusion

The paper describes extracting a visual representation at each time step and using an LSTM to fuse the sequence. Previous ground-truth vehicle-state signals, such as speed and angular velocity, may optionally be concatenated with the visual representation at each time step.

The paper's main experiments use an LSTM with 64 hidden units (Section 5). The training sequence is processed sequentially using previous visual observations.

Do not assume that previous motion is always enabled in every experiment: Table 2 explicitly compares variants with and without speed input. The exact state channels used by each reproduction target must be recorded in the experiment configuration.

### Motion prediction

The model estimates a probability distribution over feasible future egomotion/actions. It does not output vehicle-specific steering PWM, throttle, or actuator commands.

The paper studies both:
- Discrete feasible actions: straight, stop, left turn, and right turn.
- Continuous future motion, represented as a distribution over discretized action values rather than a single scalar regression output.

For the discrete task, the prediction horizon is the next 1/3 second. Do not apply that horizon to every continuous experiment without checking its specific definition.

## 2. Privileged semantic-segmentation supervision

The paper proposes joint motion prediction and pixel-level semantic segmentation supervision. This is a training-time auxiliary task under the privileged-learning paradigm:

- The visual encoder is shared.
- The motion pathway predicts future egomotion.
- An auxiliary segmentation pathway predicts pixel-level semantic labels.
- Motion and segmentation objectives jointly train the visual representation.
- Segmentation labels are not required as inputs at inference.

The segmentation branch is not equivalent to using semantic segmentation output as the sole perception input. Figure 3 distinguishes privileged training from mediated perception and motion reflex.

The paper's privileged-training experiment attaches a 1x1 segmentation classifier after fc7, pairs each BDDV clip with 10 separate BDD Segmentation images, and weights the motion and segmentation losses equally. The original source uses 19 semantic classes and ignore label 255. The PyTorch implementation processes the video frames and separate segmentation images with the same visual-encoder module, then applies a 1x1 segmentation head to the segmentation-image fc7 features.

## 3. Paper experiments are not all one configuration

Table 2 compares several visual/temporal variants, including CNN-LSTM, temporal CNN, and FCN-LSTM. In the reported discrete-action experiment, the FCN-LSTM row uses an FCN visual encoder and LSTM temporal encoder, without previous speed input. The paper separately evaluates speed-only, single-frame CNN, TCNN, and CNN-LSTM variants.

Therefore, do not combine settings from different rows or tasks and label the result simply "the paper model."

The reported common training details include:
- SGD optimizer.
- Initial learning rate: 1e-4.
- Momentum: 0.99.
- Batch size: 2.
- Learning-rate decay by 0.5 when training loss plateaus.
- Gradient clipping: 10.
- LSTM hidden size: 64.
- Evaluation with predictive perplexity and maximum-likelihood action accuracy.

These settings should be attached to the matching experiment, not blindly applied to unrelated ablations.

## 4. Distinction from the authors' original code configurations

The original TensorFlow repository exposes multiple experiment functions. They are implementation configurations, not interchangeable names for the paper's architecture.

| Original configuration | Visual backbone / path | Segmentation supervision |
|---|---|---|
| continuous_datadriven_bin | Standard CaffeNet + LRCN/LSTM path | Not enabled by default |
| discrete_fcn_lstm | CaffeNet_dilation8 | Not enabled by default |
| ptrain_1000_FCN | CaffeNet_dilation8 | Enabled |

The default continuous data-driven configuration calls common_final_settings_continous without overriding its default basenet="32s", which selects standard CaffeNet. It does not pass ptrain=True.

The separate discrete_fcn_lstm configuration explicitly passes basenet="8s", selecting CaffeNet_dilation8. The ptrain_1000_FCN configuration additionally enables ptrain=True.

Consequently, implementing continuous_datadriven_bin alone is not a faithful implementation of the paper's proposed Dilated-FCN-LSTM with privileged segmentation. It is a distinct continuous-action experiment from the authors' codebase.

## 5. Continuous data-driven configuration: verified source details

The original continuous_datadriven_bin configuration specifies:
- discretize_bin_type = "datadriven"
- discretize_n_bins = 181
- discretize_label_gaussian_sigma = 0.5
- Empirical bin statistics loaded from empirical_dist_dataDriven.npy
- Standard CaffeNet backbone by default
- LSTM hidden size 64
- A 362-logit motion head: 181 course classes and 181 speed classes

Its loss_car_loc_xy path constructs Gaussian-smoothed course and speed labels and applies separate softmax cross-entropy losses. Exact empirical boundaries are unavailable unless the corresponding statistics file is obtained or recomputed from a documented dataset.

This configuration is useful as a separately labeled source-code reproduction target. It must not replace the paper's Dilated FCN-LSTM architecture as the primary reproduction target.

## 6. Data and preprocessing constraints

The paper's BDDV experiment uses 21,808 training videos, 1,470 validation videos, and 3,561 test videos. Videos are truncated to 36 seconds, spatially downsampled to 640 x 360, and temporally downsampled to 3 Hz, yielding approximately 2.9 million frames.

The original preprocessing code extracts high-resolution frames at 15 FPS and the provider applies a shared temporal offset and stride of five to both frames and motion labels. Preserve frame/label alignment.

Do not claim exact BDDV reproduction until the original dataset, annotation definitions, train/validation/test split, and empirical bin statistics are available and verified. BDD100K is a different dataset and is not an automatic substitute.

## 7. Implementation order

The primary implementation should follow the paper's Dilated FCN-LSTM path and then add privileged segmentation supervision. The work should proceed in verifiable stages:

1. Implement and shape-test the dilated AlexNet/FCN visual encoder.
2. Implement temporal fusion with an LSTM of 64 hidden units and configurable previous-motion channels.
3. Implement the discrete-action prediction head and its cross-entropy objective, matching the paper's discrete experiment.
4. Add the auxiliary segmentation pathway and joint loss, after confirming the original segmentation label format and decoder details.
5. Implement continuous-action distributions as a separate experiment, with the binning method and prediction horizon explicitly specified.
6. Add dataset preparation and evaluation only after BDDV access and split definitions are verified.

Do not call an experiment an exact reproduction when its data, labels, architecture, loss, or evaluation protocol differs from the paper. Document each deviation.

## 8. Sources inspected

- Paper, Section 3.2 (FCN-LSTM), Section 3.4 (discrete and continuous prediction), Section 3.5 (privileged information), and Section 5 (experiments):
  https://openaccess.thecvf.com/content_cvpr_2017/papers/Xu_End-To-End_Learning_of_CVPR_2017_paper.pdf
- Original TensorFlow implementation:
  https://github.com/gy20073/BDD_Driving_Model
- Original implementation files inspected: config.py, models/car_stop_model.py, models/kaffe/caffenet.py, models/kaffe/caffenet_dilation8.py, and models/kaffe/network.py.


## 9. Privileged Training implementation status

The PyTorch implementation now includes `PrivilegedFCNLSTM` and `PrivilegedTrainingLoss`.

- The driving video stream and the separately sampled BDD segmentation image stream share the same Dilated AlexNet encoder parameters.
- A 1x1 convolution after the segmentation stream's `drop7` feature map predicts 19 semantic classes.
- Segmentation masks are resized with nearest-neighbor interpolation to the logits resolution; label 255 is ignored.
- Motion and segmentation cross-entropy losses are added with equal weights.
- Video-only inference does not execute the segmentation branch.

The source paper reports pairing each video clip with 10 BDD Segmentation images. The model supports a variable number of segmentation images per clip, but the dataset pairing loader and training loop are not yet implemented. See [privileged-training.md](privileged-training.md) and [implementation-status.md](implementation-status.md).

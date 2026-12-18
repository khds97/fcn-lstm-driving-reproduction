# Implementation status

## Implemented: discrete FCN-LSTM motion branch

The first implementation follows the paper's discrete FCN-LSTM experiment rather than the authors' separate standard-CaffeNet continuous data-driven configuration.

### Visual encoder

File: `src/driving_model/models/visual_encoder.py`

- AlexNet-derived fully convolutional visual encoder.
- POOL2 and POOL5 are omitted.
- conv3, conv4, and conv5 use dilation 2.
- fc6 uses a 6x6 kernel with dilation 4.
- fc7 is a 1x1 convolution.
- The spatial `drop7` feature map is returned.
- Grouped convolution settings follow the original CaffeNet definitions.
- LRN implements the TensorFlow channel-window formula used by the source code.
- Input contract: RGB NCHW tensors in the 0..255 range; preprocessing converts to BGR and subtracts [104.0069, 116.6687, 122.6789].
- The source discrete_fcn_lstm configuration uses 228x228 images and zero extra reflection padding; at this input size, the expected drop7 map is 27x27x4096.

### Temporal and motion modules

- `TemporalEncoder`: one-layer LSTM, hidden size 64.
- Previous-motion features are optional and disabled by default for the paper's FCN-LSTM row in Table 2.
- `FCNLSTM`: applies the visual encoder to every frame, spatially averages drop7 features, processes the sequence with the LSTM, and returns four action logits per frame.
- Action class order: straight, stop, left turn, right turn.

### Objective and metrics

- `DiscreteActionLoss`: four-class cross entropy, unweighted by default.
- `predictive_perplexity`: exponential of mean negative log likelihood over valid labels.
- `action_accuracy`: top-1 accuracy over valid labels.

### Tests authored

`tests/test_models.py` includes checks for:
- LSTM output shape.
- Required optional motion-state input.
- Four-way output shape.
- Batch/time dimension preservation.
- RGB input validation.
- Expected 27x27 spatial feature map for a 228x228 input (meta-device shape test).
- Discrete loss and evaluation metrics.

**The tests have been added but have not yet been executed in a local checkout.** Do not interpret their presence as a passing test report.

## Not yet implemented or verified

1. **ImageNet pretrained weights.** A loader now supports the authors' NumPy-serialized TensorFlow checkpoint format and converts HWIO kernels to PyTorch OIHW. However, the authors' original pretrained checkpoint path is machine-local in their repository, and no compatible checkpoint has yet been obtained or loaded. Until that checkpoint is available and its outputs are verified, the model currently uses PyTorch's default initialization and initialization is not a faithful reproduction.
2. **Privileged segmentation pathway.** The shared visual encoder plus segmentation head, ignore-label handling, and joint motion/segmentation objective are not implemented yet.
3. **Dataset and labels.** BDDV access, exact action-label construction, and official train/validation/test splits remain unverified.
4. **Training protocol.** The paper's SGD settings, sequence sampling, checkpoint selection, and held-out evaluation have not yet been wired into a complete training run.
5. **Numerical verification.** The PyTorch encoder has not yet been compared layer-by-layer against the TensorFlow source implementation or pretrained reference outputs.

## Reproduction status

Current status: **initial model implementation; not a completed reproduction**.

A faithful reproduction claim requires pretrained initialization, verified data and labels, the relevant training objectives, executed tests, and reported evaluation results.

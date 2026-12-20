# Implementation status

## Implemented: discrete FCN-LSTM motion branch

The initial model follows the paper's discrete FCN-LSTM experiment rather than the authors' separate standard-CaffeNet continuous data-driven configuration.

- Dilated AlexNet FCN visual encoder.
- POOL2 and POOL5 omitted.
- conv3-conv5 use dilation 2.
- fc6 uses a 6x6 kernel with dilation 4 and valid padding.
- fc7 is a 1x1 convolution; the spatial drop7 map is returned.
- Grouped convolutions follow the original CaffeNet definitions.
- TensorFlow-compatible channel-wise LRN.
- RGB [0,255] input is converted to BGR and mean-subtracted.
- 228x228 input produces a 7x7x4096 drop7 feature map with the source configuration's zero extra padding.
- LSTM hidden size 64.
- Optional previous-motion input is configurable and disabled by default for the selected FCN-LSTM row.
- Four-way action logits: straight, stop, left turn, right turn.

## Implemented: privileged segmentation branch

- \`PrivilegedFCNLSTM\` applies the same visual encoder instance to driving video frames and a separate batch of segmentation images.
- A 1x1 convolution after drop7 produces 19 semantic class logits.
- The segmentation stream defaults to 86-pixel reflection padding, matching the original source default; the video stream uses zero extra padding.
- The segmentation stream is optional; video-only inference returns motion logits.
- Source-style segmentation masks with shape [B,N,H,W,1] are supported by the objective.
- Ignore label 255 is excluded from segmentation cross entropy.
- \`PrivilegedTrainingLoss\` adds motion and segmentation cross entropy with equal default weights, matching the paper's reported loss weighting.

## Dataset loader added (not yet executed)

- \`ClipManifestDataset\` loads RGB frame sequences and aligned 4-class motion labels from JSONL.
- Optional segmentation image/mask pairs are loaded explicitly from the same record.
- RGB images are resized bilinearly; masks use nearest-neighbor and preserve integer IDs.
- The manifest defaults to 10 segmentation pairs per clip (paper description), configurable for source-code investigations. It rejects mismatched image/mask counts and mismatched frame/label lengths.
- This is a generic manifest adapter, not yet a verified BDDV dataset reader: source file formats, official split, class mapping, and actual BDDV target generation remain unresolved.

## Implemented: initial training pipeline (not yet run)

- \`training.py\` provides fixed-length clip collation, one-epoch training, and validation.
- Training uses the joint motion/segmentation objective, SGD, global gradient-norm clipping, and separate component-loss logging.
- Validation runs without gradient tracking and reports top-1 accuracy and predictive perplexity.
- \`scripts/train.py\` reads YAML configuration and explicit train/validation JSONL manifests, saves last and best checkpoints, and applies ReduceLROnPlateau.
- The initial collator intentionally rejects variable-length clips and inconsistent segmentation-pair counts; it does not silently pad temporal sequences.
- The default 20 epochs is an engineering starting value, not a value claimed to come from the paper.

## Tests authored, not yet executed

Tests cover model shapes, manifest loading, loss/metrics, and the fixed-length training collator. They have not been executed in a local checkout in this environment. No passing test report is claimed.

## Not yet implemented or verified

1. **Pretrained initialization:** A loader supports the original NumPy-serialized TensorFlow checkpoint format and HWIO-to-OIHW conversion, but the checkpoint has not been obtained or loaded. The current encoder uses PyTorch initialization.
2. **Data pairing:** Populate and validate real manifest records. The original provider uses 5 segmentation pairs per sub-sequence and sequential list-pointer pairing; reconcile this with the paper's 10-per-clip description before claiming faithful pairing.
3. **Segmentation labels:** Validate actual image/mask formats, class IDs, resizing, and ignore-label convention against the released files.
4. **Dataset:** BDDV access and official train/validation/test split remain unverified.
5. **Variable-length batching:** The initial collator requires equal sequence and segmentation-pair counts; variable-length batching is deferred.
6. **Numerical equivalence:** Compare PyTorch layer outputs against the original TensorFlow implementation and pretrained reference outputs.
7. **End-to-end experiment:** Run tests, a small-batch overfit check, then full training/evaluation on verified data.

Current status: **model branches, objective, generic manifest adapter, and an initial fixed-length training pipeline implemented; real-data integration, training, and evaluation not yet reproduced**.

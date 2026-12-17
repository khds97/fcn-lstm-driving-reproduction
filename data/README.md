# Dataset

## Target dataset

The target dataset is Berkeley DeepDrive Video (BDDV), introduced in Xu et al., CVPR 2017.

The paper describes dashcam video and smartphone sensor readings, including GPS, IMU, gyroscope, magnetometer, and sensor-fused course/speed measurements.

- Paper: https://openaccess.thecvf.com/content_cvpr_2017/papers/Xu_End-To-End_Learning_of_CVPR_2017_paper.pdf
- Code and dataset reference cited by the paper: https://github.com/gy20073/BDD_Driving_Model/

## Verification required before implementation

1. Confirm whether the original dataset release is still accessible.
2. Record download requirements, terms, license, and redistribution restrictions.
3. Identify the original video identifiers and train/validation/test split files.
4. Inspect sensor formats, timestamps, coordinate frames, and units.
5. Determine how future motion targets are derived.
6. Identify segmentation label source, taxonomy, resolution, and frame alignment.
7. Document missing-data handling and preprocessing.

Do not assume BDDV and BDD100K are the same dataset.

## Paper-reported experiment subset

The paper reports 21,808 training videos, 1,470 validation videos, and 3,561 test videos. It describes truncating videos to 36 seconds, resizing frames to 640 x 360, and temporal downsampling to 3 Hz.

These are paper-reported settings, not confirmation that the corresponding data and split files are available to this project.

Keep raw and processed datasets outside version control.

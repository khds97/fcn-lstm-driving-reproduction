# Original Data Pipeline Notes

This document records behavior verified in the original TensorFlow implementation
(`gy20073/BDD_Driving_Model`). It distinguishes source-code behavior from paper-level
descriptions and from decisions in this PyTorch reproduction.

## Video and temporal sampling

The original preprocessing script extracts the high-resolution video stream at 15 FPS,
with frames resized to 640 x 360. The input pipeline then applies
`temporal_downsample_factor = 5`, producing 3 FPS.

The TensorFlow input pipeline chooses one shared temporal offset
`tstart \in {0, 1, 2, 3, 4}` unless non-random downsampling is enabled. It applies
that same offset and stride to both encoded video frames and the corresponding
two-dimensional speed vectors:

- Frames: `encoded[tstart::5]`
- Motion vectors: `speed[tstart::5, :]`

This shared offset is important: independently sampling frames and labels would break
temporal alignment.

The continuous-model common configuration sets:

- `resize_images = "228,228"`
- `temporal_downsample_factor = 5`
- `n_sub_frame = 108`
- `ego_previous_nstep = 30`

The 108-frame sequence at 3 FPS spans 36 seconds. The model configuration also uses
the previous 30 temporal steps as an ego-history setting; its exact tensor wiring must
be followed in the model implementation rather than inferred from the flag name alone.

## Raw motion vector and target construction

The preprocessing code converts each JSON course/speed sample into a 2D vector:

`vx = sin(course) * speed`
`vy = cos(course) * speed`

Course is converted from degrees to radians before this calculation. The speed unit
is not established by this transformation alone and remains to be verified against
the dataset documentation.

The data provider integrates the sampled 2D velocity vectors to obtain a trajectory.
For each time index, `relative_future_course_speed` computes:

1. The difference between the future course and current course, wrapped into
   [-pi, pi].
2. The Euclidean distance between the integrated future and current positions.
3. Both values divided by the prediction horizon in seconds.

With the continuous configuration's `stop_future_frames = 1` and a 3 Hz sampled
sequence, the horizon is one sampled step (1/3 second). Thus the two continuous
targets are a course-change rate and average travel speed over that horizon, not raw
`[vx, vy]` labels and not steering/throttle commands.

At the end of a sequence, where the future index is unavailable, the original code
copies the preceding target.

## Data-driven discretization

The continuous data-driven configuration sets:

- `discretize_bin_type = "datadriven"`
- `discretize_n_bins = 181`
- `discretize_label_gaussian_sigma = 0.5`

The original implementation sets `nbins = discretize_n_bins - 1`, i.e. 180,
when constructing data-driven boundaries. It estimates quantile locations from the
empirical course and speed distributions, merges boundaries that are too close,
and interpolates the remaining boundary list to 180 values.

The resulting course and speed boundary lists are passed to `numpy.digitize`.
A list of 180 boundaries yields 181 possible digitized indices (0 through 180).
Each target dimension is then expanded to a vector of length 181 and Gaussian-smoothed.
Therefore, the model predicts two separate 181-class distributions.

This does not mean 181 equally spaced angular bins over [-90, 90] degrees. The
data-driven boundaries depend on the empirical distribution file
`empirical_dist_dataDriven.npy`.

## PyTorch reproduction implications

- Preserve the same temporal offset for frames and motion vectors.
- Keep the raw velocity-vector representation separate from the derived continuous
  target representation.
- Implement and test the course wrapping behavior at the +/-pi boundary.
- Make the prediction horizon explicit in seconds.
- Treat the two output dimensions as separate 181-class distributions for the
  data-driven experiment.
- Do not fabricate empirical boundaries. Exact data-driven bin reproduction requires
  the original empirical distribution statistics or a newly computed distribution
  from an explicitly documented substitute dataset.
- Do not claim exact BDDV reproduction until the original data, splits, statistics,
  and preprocessing assumptions are verified.

## Source files inspected

- `data_providers/nexar_large_speed.py`
- `models/car_stop_model.py`
- `config.py`
- `data_prepare/prepare_tfrecords.py`
- `data_prepare/json_to_speed.py`

## Privileged segmentation stream: source-code behavior

The paper's privileged-learning experiment describes pairing each BDDV clip with
10 BDD Segmentation images. The released TensorFlow provider does not implement
that pairing as a clip-keyed lookup:

- `city_frames` is a module constant set to 5.
- The provider reads image and label path lists separately and asserts that the
  two lists have equal lengths. Entries are paired by line index.
- For each provider batch it computes
  `city_batch = len_downsampled // n_sub_frame`, then reads
  `city_frames * city_batch` consecutive image/mask pairs from a shared
  `city_pointer`.
- The resulting tensors are reshaped to
  `[city_batch, 5, height, width, channels]`.
- The pointer advances sequentially and wraps around the paired lists. The code
  shown does not use a BDDV clip identifier to select segmentation images.

Therefore, `city_frames=5` is the source provider's per-subsequence grouping
value; it is not evidence that the paper's stated 10-image pairing is actually
implemented as 10 images per BDDV clip. This reproduction keeps the distinction
explicit. The new manifest loader supports an explicit configurable number of
pairs (default 10 to reflect the paper description), but does not fabricate
clip-to-segmentation associations. A manifest must state those associations.

The original provider resizes segmentation images with nearest-neighbor
interpolation. It resizes the paired color images with nearest-neighbor in the
reader, then later resizes the color stream bilinearly when `resize_images`
is enabled; the mask stream remains nearest-neighbor. Class-ID mapping in the
released segmentation files still requires validation against actual files.

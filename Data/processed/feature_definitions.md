# Phase 2B feature definitions

## Inputs and time axis

Each MP4 is one complete round-trip scan trial. The physical label comes
from the collector's folder assignment. The filename clock provides
acquisition order, with unverified wall-clock dates and intervals. The
working input is the processed screen recording in `Data/`.

`video_id` is the input path relative to `Data/`, without the MP4 extension.
`frame_index` is the zero-based decoded presentation-frame index. The
original manifest verified zero starting PTS and a constant packet PTS
increment for each stored clip. The relative timestamp is
`frame_index * pts_step_ticks * pts_time_base` in seconds. This describes
the encoded video time axis, approximately 18 frames/s. The CTX 3030
internal update rate, screen history and physical event onset remain
unknown. Acquisition or re-encoding may have altered original camera timing.

## From image grids to sequences

Convert each 480 x 284 RGB frame to Pillow's byte-quantized HSV. Hue is
mapped by `hue_byte * 360 / 255`. A pixel is warm-eligible when hue is in
0-65 or 335-360 degrees and cool-eligible in 165-255 degrees. Both use
`value_byte >= round(0.32 * 255) = 82`.

For each rectangle or union of strips R, let M be its number of pixels.
At each frame n, compute two region averages:

- **Binary area** = number of eligible pixels with
  `saturation_byte >= round(0.12 * 255) = 31`, divided by M.
- **Continuous chroma** = mean of `chroma_byte / 255` over the same region,
  with zero at ineligible pixels. The Phase 2A implementation computes
  `chroma_byte = (saturation_byte * value_byte + 127) // 255`.
  This is the quantized product S x V for S and V normalized to [0, 1].
  The continuous feature includes low-saturation pixels at lower weight.

Both outputs are dimensionless and lie in [0, 1]. Area is a fraction of
region pixels. Chroma is normalized display color intensity. Neither is
a count of physical electromagnetic measurements.

| Series | Region | Color |
| --- | --- | --- |
| c[n] | Coin, unchanged from Phase 2A | Warm |
| b[n] | Battery, extended to the left | Cool |
| g[n] | Gap, unchanged from Phase 2A | Cool |
| e[n] | Rightmost 8 px and bottommost 8 px inside the valid plot | Cool |
| Full plot | Entire valid detector plot | Cool |

Exact coordinates and settings are in `feature_config.json`. Right and
bottom strip pixels are counted once where the strips meet. Edge pixels
can overlap the other feature regions and are retained in those regions
according to their existing geometry. Phase 2A used a four-sided ring
for its edge diagnostic; this export uses the requested right and bottom
strips only. No background subtraction or crosshair suppression is
applied. The hue masks have been reviewed visually on development clips;
pixel-level precision or recall was not measured.

## Frozen split and limitations

`dataset_split.csv` was created before Phase 2B extraction and analysis.
It keeps complete trials together and records which trials were reserved
for review in Phase 1 and Phase 2A. The 38 Phase 2A clips are development.
The `confirmed_session_id` field is blank where the actual session is
unknown. `inferred_recording_group` uses same-subtype acquisition order
and filename-clock gaps above 120 seconds as grouping clues.
`split_block_id` identifies the whole consecutive blocks assigned
together, with the selection rules in the configuration.

The held-out trials are separate scans of the same six physical objects.
Several inferred recording groups have disjoint chronological blocks in
both partitions. The split therefore estimates repeat-scan performance on
these objects, and it does not validate new-specimen or independent-session
generalization. Phase 1 performed dataset-wide quality checks and an
exploratory color diagnostic, so "test" indicates held out from future
tuning and Phase 2B descriptive analysis. It is not a claim of zero
prior exploratory exposure.

## Course connection

- Lecture 15, p. 2 (Digital Images) models pixel values on a spatial
  grid; the project maps each image grid to region averages.
- Lecture 15, p. 8 illustrates thresholding; the binary color area
  applies thresholds to hue, saturation and brightness.
- Lecture 7, p. 9 defines uniform sampling and `f_s = 1/T_s`.
  Pages 11 and 13-15 relate digital and physical frequency and describe
  aliasing; p. 18 gives the band-limited sampling condition. These only
  justify interpreting the stored video time axis. The HSV rules, regions
  and continuous chroma score are project-specific definitions.

## Reproduction

From the project root, with Python 3.10+, NumPy, Pillow and ffmpeg on PATH:

```text
python -B -m diagnostics.phase2b.run extract --jobs 4
python -B -m diagnostics.phase2b.analyze
```

The first command reads the frozen split and the Phase 1 video manifest.
The second checks all rows for integrity and only retains development
features for descriptive metrics and plots. Retain the split file as
the partition source of truth. `freeze-split` is the recorded metadata-only
creation command for a clean copy without that file.

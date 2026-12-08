# ECE 5415 Coin Cell Battery Detection

An offline Cornell Tech DSP study by Junyi Cheng. The engineering question is whether screen-derived signals can reduce Coin-to-Battery false alarms while preserving Battery recall. The undergraduate recordings show a commercial metal detector display. Four regions yield warm and cool activity time series. The study compares frequency characterization, causal moving averages, the student-designed complementary FIR bank, and joint spatial features.

## Dataset and scope

The archived study uses 804 bench scans and 131,420 video frames from six repeatedly scanned physical specimens plus Empty controls. One video is one round-trip trial. Development has 608 trials and held-out has 196. The test set is a repeat-scan test of the same specimens. The encoded video clock is approximately 18 Hz. Detector refresh timing, clinical performance, real-time performance and generalization to independent specimens remain unverified.

## Code and environment

- `diagnostics/inspect_dataset.py` and `phase2a/`: video decode, initial ROI review and shared HSV worker.
- `diagnostics/phase2b/`: exact split and processed region features.
- `diagnostics/phase3a/`: DFT/FFT, one-sided PSD, native band integration and figures.
- `diagnostics/phase3b/`: causal MA, FIR validation and development experiments. `student_bank.py` is the student's complementary design with documented debugging.
- `diagnostics/phase4a/`, `phase4a1/`, `phase4b/`: development selection, spatial ablation and frozen evaluation/reporting.
- `Data/processed/`: feature configuration and definitions. See [data access](Data/README.md) for files requiring separate approval.
- `results/`: selected archived aggregate results, final parameter freeze and filter-validation files.
- `scripts/` and [verification report](docs/reproducibility_report.md): standalone numerical checks and paper asset materialization.

Use Python 3.12 and install dependencies in an isolated environment:

```text
python -m venv .venv
python -m pip install -r requirements.txt
python -m scripts.verify_release
```

Run the last two commands with the virtual environment active. The verification environment used Python 3.12.16, NumPy 2.3.5, Pillow 13.0.0 and FFmpeg/ffprobe 9.0.1 for video. The venv creation is setup guidance; verification ran with those versions in the installed runtime. FFmpeg and ffprobe must be on PATH for raw clips. Logistic regression uses the project's NumPy implementation. The older undergraduate ML stack is outside this release.

## Reproduce with approved inputs

Run in a **disposable copy** of the repository so generated results cannot overwrite reference files. Place the authorized inputs at the locations in [data access](Data/README.md). Preserve original bytes and file names because the evaluator checks checksums. Use `python -B` if you want to avoid Python cache files.

| Stage | Command from repository root | Verification scope |
| --- | --- | --- |
| Raw archive inspection | `python diagnostics/inspect_dataset.py Data` | Documented. Use the supplied original manifest for frozen scoring. |
| Raw preprocessing | `python -m diagnostics.phase2b.run extract --jobs 4` | The underlying exact extractor was rerun for seven clips and 1,146 frames. Full extraction was not rerun in this verification. Preserve the archived split. |
| Development spectral analysis | `python -m diagnostics.phase3a.run` | Rerun on all 608 development trials. |
| MA diagnostic | `python -m diagnostics.phase3b.run baseline` | Rerun on 608 development trials. |
| FIR bank checks and trials | `python -m diagnostics.phase3b.run check-student-bank` then `python -m diagnostics.phase3b.run student-bank-trials` | Both rerun and compared to archived coefficients and reconstruction checks. |
| Historical model development | `python -m diagnostics.phase4a.run` then `python -m diagnostics.phase4a1.run` | Documented. Calibrated models were carried over unchanged. |
| Frozen scorer | `python -m diagnostics.phase4b.run evaluate` then `python -m diagnostics.phase4b.run report` | Rerun and matched archived predictions, confusion counts and final metrics. `evaluate` requires a clean run directory without an existing sealed evaluation JSON or evaluation hash. Reuse the configuration and its existing freeze hash; do not run `freeze` to recreate the paper results. |
| Paper assets | `python -m scripts.build_paper_assets PATH_TO_AUTHORIZED_PROJECT PATH_TO_OVERLEAF_COPY` | Tested against the authorized local-layout image and CSV sources. This crops archived evidence and writes LaTeX tables. |

## Frozen features and models

Let the common classification source centers be zero-based indices `15 <= n < N-15`. Raw statistics use those centers. A causal FIR with delay `D` contributes its output at `n+D` for the same center. All classifiers use the original model-specific frozen scaling and cutoff. Use `frozen_model_configurations.json` and each model's input list for exact replication.

| Model | Inputs |
| --- | --- |
| M0 | Raw Battery ROI cool chroma mean and maximum. |
| M2-5 | Fourth-order MA mean and maximum on Battery ROI chroma. |
| M3-21 | M0, signed mean Battery-minus-Gap cool chroma, twentieth-order FIR mid-band energy share. |
| N0 | M0, Battery–Gap contrast, raw warm Coin ROI mean and maximum. |
| N1 | N0 plus relative cool activity. It uses only raw ROI signals. |
| N2 | N1 plus twentieth-order FIR mid-band energy share. |

Relative cool activity is Battery cool mean divided by Battery cool mean plus Coin warm mean plus `1e-12`. For FIR energy share, mean-remove each of the three aligned channel sequences, compute its squared amplitude with periodic Hann-squared weights divided by the sum of weights, and divide the mid-channel energy by the sum of channel energies. Use zero when the denominator is at most `1e-14`. These overlapping bands do not supply a Parseval decomposition of the input.

The logistic model uses training-only feature means and population standard deviations, with scales below `1e-12` replaced by 1, and summed binary logistic loss with `(1/2C)||w||²` where the intercept is exempt. Development used inferred recording groups in three outer and two inner folds. Frozen cutoffs were calibrated from grouped development out-of-fold scores, then applied to predictions using the saved dev-only refit. A score equal to its saved cutoff is Battery. The freeze records the model-specific C, scaling values, weights and threshold.

## Main held-out result

N1, the prespecified primary candidate, reduced Coin false positives from 60/72 to 28/72 relative to M0 (53.3% relative reduction). It detected 96/97 Battery scans (99.0% recall) and obtained F1 0.7869. Empty false positives rose from 22/27 to 23/27. The FIR-based pipeline reduced Empty false alarms, with accompanying spatial input changes. See [the aggregate metrics](results/classification/final_test/final_metrics.csv) for all six models.

## Data availability and AI assistance

Obtain approved processed inputs through the course-authorized channel. Raw clips, private lectures and legacy undergraduate hardware materials are outside this release. See [Data/README.md](Data/README.md) and [AI_USAGE.md](AI_USAGE.md) for the history of student work, AI-assisted debugging and verification.

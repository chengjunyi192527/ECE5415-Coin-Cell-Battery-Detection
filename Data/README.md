# Data access

The staged repository contains the feature configuration, definitions, aggregate tables and the final parameter freeze. The local author-controlled reproduction archive containing trial IDs, timing metadata, framewise signals and predictions requires separate sharing approval. The original videos require their own permission review.

After approval, extract the private input ZIP into a disposable clone root. Preserve path capitalization and bytes. It supplies `Data/processed/{features,trial_metadata,dataset_split}.csv`, `diagnostics/phase2b/development_summary.json`, the original inspection metadata and the hashed historical inputs under `results/classification/`. It also contains the archived final prediction CSV under `archive_reference/` for comparison. The ZIP does not supply raw video.

The original video root must be `Data/` with the folders `Battery/{CR1620,CR1632,CR2032}/`, `Coin/{Nickel,Penny,Quarter}/` and `Empty/`. Use the original filenames. The manifest depends on raw-file SHA-256 and PTS. Paths and timestamps reflect the original acquisition records. The repository has no clinical data authorization or data license. Desk and display clips should only be shared using a course-approved access channel.

For the paper-assets command, use a source tree containing the archived figures described in the local Overleaf provenance manifest as well as the approved data. Assets made from individual scans and detector screenshots are not part of the staged GitHub files.

# AI usage log

## 2026-11-30 — Project inventory and data provenance

- AI assistance: inventoried the workspace, read the syllabus and relevant lecture slides, and inspected the existing proposal. Queried MP4 container metadata for all 804 clips and inspected frames, relative frame timestamps, and exact frame duplicates in seven sample clips.
- AI assistance: read the original project’s camera, scan, video preprocessing, and inference code. Compared the code with the stored clips and consulted the official Minelab CTX 3030 instruction manual and specifications for the FE–CO axes, Target Cursor, Target Trace, and timing terminology.
- AI assistance: discussed using no-object scans as a separate control, using acquisition order to group scans, and keeping a runnable Notebook with saved outputs. No DSP algorithm, classifier, experiment results, or graded report or presentation content was produced by AI.
- Student-provided evidence: each clip represents a round-trip scan with the object removed and repositioned between scans. Each object type used one repeatedly scanned specimen. The student reported consistent collection conditions for the major batches and cautioned that the Raspberry Pi clock might not have been synchronized. The student supplied the original project scripts and the empirically drawn ROI reference.
- Ground-truth provenance: the student confirmed that the folders were assigned according to the physical object placed in each scan, with `Empty` representing a no-object scan.
- Verification status: the camera configuration and clip metadata support a nominal video frame rate of about 18 fps. The precise export path for `_p.mp4`, the detector display update rate, and the trace persistence in the recording mode remain to be confirmed. The original model was not run and its training split was not verified.

## 2026-11-30 — Dataset-only inspection

- AI assistance: created and ran an inspection script. It checked metadata, packet timing, and file hashes for all 804 clips, decoded 131,420 frames, extracted 35 review frames, and generated provisional ROI, color, and geometry diagnostics.
- Student-provided evidence: physical folder labels, the one-round-trip-per-clip protocol, repeated use of one specimen per object type, and consistent collection conditions.
- Verification status: checked manifest coverage, extracted frame references, and the diagnostic images. The ROI and color rules await manual validation. No filtering experiments or classifier evaluation were performed.

## 2026-11-30 — Phase 2A development diagnostics

- Student input: inspected Phase 1 image panels and identified missed warm traces, cyan crosshair fringes, repeated edge activity, narrow Battery ROI coverage, and strong Empty persistence.
- AI assistance: built and ran development-only diagnostic comparisons for color masks and chroma, ROI shifts and exclusions, crosshair candidates, and Empty-derived background methods. Exported framewise candidate features, figures, a clip-role manifest, and exploratory findings for manual review.
- AI assistance: checked the connections to Lecture 15 pages 2, 4, 5 and 8. The diagnostic settings, masks, model estimates and observations are provisional. No FIR design, final classifier, evaluation on test data, or graded submission was produced.
- Validation: clip roles were disjoint, the Empty background was fit on development controls only, and the feature and figure outputs were checked against the run. Student review of the Phase 2A overlays and manual trace annotations remains pending.

## 2026-11-30 — Phase 2B full feature export

- Student decisions: approved the Phase 2A direction and specified the locked HSV feature definitions, expanded Battery region, right/bottom edge measurement, and unsuppressed reference.
- AI assistance: implemented and froze a chronology-based whole-trial split before extraction, exported the ten candidate features for 804 videos, and generated development-only time-domain plots and descriptive statistics.
- Validation performed by AI: checked the input hashes, provenance and split roles, output keys, timestamps, values and frame counts. Cross-checked 4,247 prior Phase 2A rows and independently checked the edge pixel union on a development frame.
- AI assistance: checked the relevant Lecture 7 and 15 pages and documented limitations. No test-feature analysis or tuning, FIR design, classifier evaluation, or graded submission was produced.

## 2026-11-30 — Phase 3A frequency diagnostics

- Student direction: requested development-only full-trial FFT analysis, the four exploratory bands, and an evidence-led assessment of the low-pass hypothesis.
- AI assistance: implemented the exploratory Hann periodogram, AC/DC and native-band calculations, spatial comparisons, validation checks, and figure exports. Used the frozen Phase 2B split and features to compute 4,864 spectra from 608 development clips.
- Validation performed by AI: checked odd and even one-sided scaling against a direct DFT, checked Parseval and band-sum identities, and reviewed the output figures. Verified relevant course pages in Lectures 7, 8, 9 and 11.
- AI assistance: wrote the English diagnostic findings for student review. The student has not yet independently reproduced or interpreted the Phase 3A output. No test performance, FIR parameter optimization, or graded submission was produced.

## 2026-11-30 — Phase 3B baseline and student FIR checkpoint

- Student direction: requested development-only comparison of five causal moving averages and proposed an odd-length complementary Hamming FIR filter bank with 1 and 3 Hz candidate boundaries.
- AI assistance: implemented and ran descriptive moving-average comparisons and response checks on the frozen 608 development trials. Prepared the independent filter-bank validation and trial diagnostics harness, verified lecture references, and documented boundary handling, delay, and fair comparison choices.
- Verification by AI: checked the moving-average difference equation, impulse and step behavior, group delay and analytic frequency response. Tested the bank checker with synthetic coefficients and a deliberately broken bank. The student-owned Hamming coefficient function remains unimplemented, and no project filter-bank result is recorded yet.
- Student validation pending: implement and explain the complementary prototype construction, run the supplied checks, and review the feature choices. No held-out performance, final FIR parameter selection, or graded report was produced.

## 2026-11-30 — Phase 3B student FIR implementation debug and verification

- Student contribution: supplied the sinc prototype construction, unity-DC normalization, and complementary low/band/high coefficient design in student_bank.py, after studying the mathematical derivation.
- AI assistance: corrected the missing NumPy import, replaced the unintended Hann window with the specified Hamming window, and strengthened sample-rate validation. Kept the student's prototype and complement algebra.
- AI verification: added independent checks of the prototype formulas, symmetry, DC gains, impulse summation, numerical phase slope and causal reconstruction. Evaluated the corrected coefficients on the frozen development trials, generated comparison figures and descriptive tables, and documented candidate decisions for the student's review.
- Student validation still pending: independently explain the corrections and evaluate the delay and feature trade-offs. No held-out feature statistics, test performance, final classifier or graded submission was produced.

## 2026-11-30 — Phase 4A grouped development classification

- Student direction: specified the proxy methods, binary targets with separate Coin/Empty FPR, allowable length and feature comparisons, success criteria, and the held-out confirmation gate.
- AI assistance: prepared and ran the matched-support experiment, a regularized logistic regression solver, shared grouped nested folds, training-only threshold selection, evaluation tables, figures, and an exploratory findings note.
- AI verification: checked the frozen input fingerprints, group separation, training-only standardization, score/threshold reconstruction, confusion counts, and result figures. Candidate selection and thresholds are available for student review.
- Student interpretation and confirmation remain pending. No held-out performance, model deployment, or graded submission was produced.

## 2026-11-30 — Phase 4A.1 targeted Coin ROI ablation

- Student direction: identified Coin ROI warm chroma as a missing physically motivated input, specified the relative activity, FIR versus FFT ablations and one quadratic extension, and requested the existing nested protocol and held-out confirmation gate.
- AI assistance: audited prior feature usage, added the development-only ablation driver and diagnostic figures, computed the seven-type distributions and paired errors, and drafted an English findings note and model proposals for student review. The classifier, filter bank, ROI extraction and recording-group rules were reused.
- AI verification: checked the frozen feature fingerprints and exact prior fold assignments, recovered the historical controls from their archived OOF predictions, checked the counts and fits, and reviewed the output figures. The note includes a worked verification path for reconstructing a feature and score from the exports. Student reproduction, interpretation and confirmation remain pending. No held-out outcomes or graded submission were produced.

## 2026-11-30 — Phase 4B final held-out evaluation

- Student decisions: confirmed the Phase 4A.1 evidence, designated N1 as primary, and chose six models including the MA and FIR comparisons. Authorized the single held-out evaluation and ended feature and parameter tuning.
- AI assistance: prepared the development-only freeze and refit verification, ran the single locked test scoring pass, generated the final descriptive tables and figures, and drafted English evidence notes for student interpretation and presentation preparation. The student's FIR construction and the earlier extraction, classifier and split were reused.
- AI verification: checked the archived development fits and calibration cutoffs, frozen configuration and input hashes, trial coverage, fixed predictions, confusion counts, rank metrics, and exported figures. No held-out outcome was used to change a feature, model or cutoff. Student review of the figures, computations and scientific interpretation remains pending. No graded report or final presentation was produced.

## 2026-11-30 — Phase 5A.1 presentation evidence and outline

- Student direction: supplied the title, subtitle, eleven-slide sequence, evidence requirements and ten-minute time limit. Requested preparation materials for student review and authorship.
- AI assistance: selected archived real detector frames and existing figures, prepared byte-identical evidence copies and a provenance manifest, linked quantitative claims to saved data, checked the lecture page references, and drafted the English outline and review questions.
- AI verification: checked the copy hashes, slide timings, numerical comparisons and the individual N1-to-N2 decision change. Used archived results without training, tuning, feature extraction or a new test run. Slide composition, final interpretation and rehearsal remain the student's work.

## 2026-12-01 — Phase 5A.2 editable presentation working draft

- Student direction: specified the title, slide sequence, timing, visual style, scientific caveats and scope of the working draft. The evidence and evaluated methods came from previous project phases.
- AI assistance: organized and formatted the evidence into an editable PowerPoint draft, selected evidence crops, generated concise slide text and speaker prompts, and documented page-level sources. Created the slide build source, preview PDF and contact sheet.
- AI verification: checked the syllabus and final project requirements, reconciled the figures and numbers with archived evidence, checked native chart data and notes, and rendered and reviewed the slides. The presentation author reviewed in the source proposal metadata is Cheng, Junyi. No experimental results or frozen configurations were changed.
- Student responsibilities: review and revise the draft in your own words, confirm the personal motivation and interpretation, rehearse the technical explanations, and carry the disclosure into the submitted work.

## 2026-12-02 — Slide 4 explanation edit

- Student direction: requested the plain-language color-activity fraction and the four-step illustration from ROI pixels to a time series.
- AI assistance: formatted the editable fraction and schematic, kept the exact quantized definition in the notes, and verified that only Slide 4 and its notes changed in the PowerPoint package. The original evidence and feature implementation were retained.

## 2026-12-02 — Slide 5 PSD explanation edit

- Student direction: requested a three-step DFT, frequency-axis and PSD explanation, with a visual link from the 0–1 Hz band to its power share.
- AI assistance: edited Slide 5 in a revised PowerPoint copy, retained the archived PSD traces and displayed the saved median shares as editable bars. Added the full Hann window, one-sided normalization and linear band-power calculation to the notes. Rendered the revision and verified preservation of all unrelated slide parts.

## 2026-12-02 — Slide 6 filter-order edit in v2

- Student direction: requested order-based FIR notation, a clearer waveform comparison and separation of development signal metrics from the held-out result.
- AI assistance: edited Slide 6 and its notes, reformatted the archived Battery, Coin and Empty traces, and calculated the displayed Coin reduction percentages from the archived retention values. Checked the rendered slide, the original waveform pixels and all unrelated slide parts. The experiments were not rerun.

## 2026-12-02 — Slide 7 complementary FIR explanation

- Student direction: specified the order-20 filter construction, an actual scan with aligned decomposition and reconstruction, and the derivations and order comparison for the backup slides.
- AI assistance: edited Slide 7 and backups A and B, computed a presentation-only visualization for the archived CR2032 development trial using the frozen coefficients, and recorded its source and alignment. Verified the per-trial reconstruction and the archived maximum over 608 development scans, reviewed renders, and checked that all other slide and notes parts were unchanged. Saved a revision based on v2 because the original file was open.
- Student verification pending: explain why summing the three causal outputs introduces a delay and why reconstruction and classification are separate evaluations. No classifier training, parameter selection, or new performance evaluation was performed.

## 2026-12-02 — Slide 8 joint spatial features

- Student direction: specified the link to the FIR filter bank, the original ROI image, the hypothetical comparison values and the N1 decision workflow.
- AI assistance: rebuilt Slide 8 and its speaker notes using the verified N1 inputs. Reused Slide 4’s CR1620 image, checked both illustrative ratios and recorded the original scatter and N0/N1/N2 comparison for Q&A. Verified that the other slides and their notes match the v2 Slide 7 revision.

## 2026-12-02 — Draft v3 conclusion and presentation timing

- Student direction: specified the M0, M3-21 and N1 results narrative, moved ablation and failure analysis to Q&A, outlined the conclusion, and assigned the 10-minute speaking times.
- AI assistance: updated the timing and Slide 9 notes, formatted the conclusion using archived metrics, moved and renumbered the backups, and produced the PowerPoint, PDF and preview. Reviewed all 16 slides, checked the slide order and timing, and verified that visible Slides 1–9 match the source deck.
- Experimental scope: the revision used frozen study outputs. No new fitting, filtering, parameter selection or evaluation was performed.

## 2026-12-07 — Conference-paper scaffold and repository preparation

- Student direction: specified the scientific narrative, evidence boundaries, submission format and sharing approval gates. The previously documented student complementary FIR implementation remains in the release.
- AI assistance: audited the project and local lecture citations, assembled an IEEE LaTeX scaffold with author TODOs, formatted evidence and equations, checked source citations, and prepared a publication file manifest and local reproducibility instructions.
- AI verification: reran seven raw-clip extractions, the development spectrum and FIR diagnostics, and the held-out scorer using the frozen model parameters in a separate copy. Checked predictions, thresholds and logged comparisons against the archived results.
- Author contributions pending: write and review report prose, confirm disclosures and sharing permissions, and review the completed report. No student prose was edited in this step. The repository was prepared locally and remains unpublished.

## 2026-12-07 — Editing the student-authored report

- Student contribution: supplied the complete English report draft and requested limited factual correction and completion of missing implementation details.
- AI assistance: integrated the student's prose into the IEEE source, checked claims against the archived experiments, corrected evaluation and signal-processing wording, filled the missing N0 feature definition, and replaced hard-coded references with LaTeX labels and BibTeX citations. Revised the disclosure to reflect the recorded roles and recompiled and inspected the report.
- Verification scope: used earlier frozen experimental results. The student still needs to confirm the disclosure and the repository and data access details.

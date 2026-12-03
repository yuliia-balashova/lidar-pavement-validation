# lidar-pavement-validation

Version 1.1.2 accompanies the revised IJPE manuscript *Machine-Learning Assessment of Pavement Geometric Deformation from Mobile LiDAR under Spatially Independent Validation* by A. Balashov, V. Demianenko, Y. Balashova, E. Lando and H. Ishutina. The article is under review.

**Local verification completed.** On 2026-12-02, Yuliia Balashova ran the candidate on Windows 10 (64-bit), Python 3.12.10, with all five pinned dependencies, including XGBoost 3.4.1. All 13 regression tests, prefilter and geometry controls, neural functional checks and both artificial demos passed. Saved-model replay checked 2556 prediction rows with maximum absolute difference 0.0. Version 1.1.2 changes release metadata and documentation only relative to the tested 1.1.2-rc1 sources; Python code, configurations and dependencies are unchanged. See `RELEASE_CANDIDATE_CHECKS.md` for evidence and the earlier limited Linux audit. Final GitHub Actions and publication are separate release steps; this document does not certify their completion.

Repository: https://github.com/yuliia-balashova/lidar-pavement-validation

Software DOI: https://doi.org/10.5281/zenodo.24796320 (reserved for this version; registration occurs when the Zenodo record is published).

The software evaluates transfer of four **geometric pseudo-labels** (Dmean, RD, RA and RW) and the effect of random, buffered-block and section-held-out validation. It does not supply field-confirmed defect labels or a validated maintenance decision system. All thresholds and model choices are explicit. The study data and trained study weights are excluded.

## Install

The local all-model verification used Windows 10 (64-bit), Python 3.12.10, with the versions in `requirements.txt`. The earlier Linux audit is documented separately:

```bash
python -m pip install -r requirements.txt
```

The requirements use the standard `xgboost` distribution for platform portability. The equivalent CPU distribution `xgboost-cpu==3.4.1` was used in the verified Linux runs. Install **one**, not both, because they provide the same Python module. No alternative regressor is silently substituted for XGBoost.

## Complete model-stage example

```bash
python demo.py --output demo_run
```

This creates 485 artificial overlapping windows from five continuous surfaces, generates all six evaluation designs, then trains every model family on one LOSO, one random and one buffered-block split. It exports fitted states, reloads them, compares every prediction and calculates metrics. `--all-folds` runs all 30 splits of the five-section example. The eight-section field study has 33 splits. Artificial examples verify execution, not field performance.

## Raw LAS processing

```bash
python raw_demo.py --output raw_demo_run
```

This separate artificial LAS example exercises the original-point processing, corridor construction, exact-window audit, dataset assembly and all split checks. It is a software control without field observations.

For a new survey, provide a CSV with `section,file` and optionally `sha256`. Paths are relative to that manifest (absolute local paths also work). Section IDs must be unique strings. A minimal example is:

```csv
section,file
S01,section_01.las
S02,section_02.las
S03,section_03.las
```

The supplied reader handles **uncompressed LAS 1.2 point format 2**, as used for the study crops. Compressed LAZ and other formats must first be losslessly converted to this format while preserving XYZ precision and point order; the reader rejects unsupported files. Conversion changes file hashes, so retain the original file and the conversion record. The package does not claim byte-identical reproduction after arbitrary resampling or reordering.

```bash
python run.py raw --manifest survey_manifest.csv --output raw_sections
python run.py assemble --sections-root raw_sections --output survey_dataset
python run.py validate --dataset survey_dataset
```

Each section is processed independently and has a checksum-verified completion record. More sections can be added by rerunning `raw` with a manifest containing the additional sections. Completed matching checkpoints are verified and reused; incomplete or changed outputs require a new destination. Assemble only after the required sections are complete. At least three retained sections and adequate support for the specified inner validation are required; the study rules require at least 10 inner-validation and 100 inner-fit windows. Small datasets can fail these requirements explicitly.

The sequence is: deterministic road-aligned frame; isolated-low-return filtering; lower-surface cells; geometric corridor boundaries; guard/core/profile checks; successful interior depression component; four-phase, supported separated-level and coherent-jump checks; deterministic profiles, features and 128/512-point inputs. `window_audit.csv` retains rejected windows and their reasons. No model performance is used to choose windows. Successful component construction remains an explicit condition on the target population. The rules describe geometric support, not independently verified asphalt edges or lanes.

For the curvilinear sensitivity analysis of a crop already processed by `raw`:

```bash
python run.py curve --file section_01.las --section-root raw_sections/S01 --output curve_check
```

It refits a quadratic alignment from supported corridor midpoints and evaluates principal, alternate-lower-cell-phase, dense-grid and matched straight-frame windows using the original R4 procedures. It is an additional geometry check; it does not automatically replace a rejected section in the primary cohort.

**Survey-generated outputs are private by default.** `source_private.json` contains coordinate transforms. Derived local geometry, observation identifiers, model weights and maps can still reveal survey provenance. Keep these outputs outside the public source repository.

## Historical completed source-file verification for 1.1.1

All nine original LAS crops were reprocessed. The 1700-window cohort, profiles, sampled point arrays, original point identities and all 33 outer/inner splits reproduced the frozen study. Saved-state inference on the regenerated inputs checked 108800 rows. Fresh XGBoost selection and refitting on all 33 splits reproduced 10200 prediction rows exactly. Neural models were applied from saved states; full neural retraining was not part of this audit. See `VERIFICATION.md`. These are reproducibility checks, not independent field validation.

## Adapter for externally approved windows

If a survey already has its own documented admissibility process:

```bash
python run.py prepare --manifest window_manifest.csv --output my_dataset
```

The manifest requires `patch_id,section,s_start,n_center,points_file,quality_approved`. The point CSVs require `s,n,z,source_point_id` in metres. `s` is relative to the window centre in a 2 m window; `n` spans a 4 m core and 1 m guards (from -3 to +3 m). Heights must share a within-section datum. If each window uses a local height zero, supply its additive `z_offset` in the manifest. Repeated source IDs must reconstruct the same XYZ observation and may occur only once within an individual window. Numeric IDs and leading zeros are preserved as strings.

For blocked designs, also supply `section_s_min,section_s_max` consistently for every window of a section, or create `inputs/section_extents.csv` with `section,s_min,s_max`. These are the **original crop bounds**, not the extrema of retained windows. This adapter checks its documented model-stage conditions; it does not certify upstream material or lane identity or replace the raw admissibility audit.

## Splits, training, replay and metrics

```bash
python run.py splits --dataset my_dataset
python run.py validate --dataset my_dataset
python run.py train --dataset my_dataset --output my_results
python run.py replay --dataset my_dataset --models-root my_results --output replayed
python run.py evaluate --predictions replayed/replayed_predictions.csv --dataset my_dataset --output metrics
```

`split_audit.csv` reports exact shared source-point occurrences, rectangle overlap, gap and training/test sizes. LOSO withholds a complete section. Blocks use explicit source-crop bounds and enforce an edge-to-edge longitudinal gap across the entire transverse width. An explicit `--infer-section-extents` option exists only for exploring new datasets without original bounds; it is recorded and is not exact reproduction of the article. Fractional buffers have distinct names and duplicate split IDs are rejected.

`train` accepts `--models baselines XGBoost PointNet2Type Hybrid`, `--budget 128|512` and the neural-model `--seed`. XGBoost uses `primary_seed` from the frozen dataset `config.json`; that actual seed is recorded in predictions, training metadata and the replay catalogue. Selection uses only an inner training section, followed by a fresh fit on the complete outer training fold. Early stopping cannot occur before epoch 10, but the selected best epoch and subsequent refit can precede epoch 10. Configurations are never selected using outer test observations. Neural caches depend on points, grouping settings and implementation; resume fingerprints include dependent code. Changed dataset/split protocols require a new results directory.

A completed training run exports `model_catalog.json`, `expected_predictions.csv` and `REPLAY_MANIFEST.json`. Replay verifies dataset and model hashes and checks every exported test row, including constants and direct geometric comparators. For previously completed compatible training outputs, use `run.py export --dataset DATASET --models-root RESULTS` first. Export is for matching data and training outputs; it does not establish the provenance of unrelated weights.

Metrics use SI units: depth and width errors in metres; RA in square metres; R2 dimensionless. Macro statistics give each fold equal weight. Pooled statistics combine test occurrences; repeated random occurrences are not independent physical examples. Sparse direct geometry has incomplete coverage and its errors are conditional on success. XGBoost and Hybrid engineered features use full core geometry; matching windows does not make their information identical to sparse point-only inputs.

For paired uncertainty on fixed LOSO predictions:

```bash
python paired_comparison.py --predictions my_results/xgboost/predictions.csv my_results/baselines/predictions.csv --output paired_errors
```

This resamples complete section clusters, preserving paired errors and within-section windows. It describes the available sections of one corridor, not independent-road uncertainty.

## Recovered archival table

Authors with the original 762-row CSV can run the explicitly retrospective analysis:

```bash
python archival_sensitivity.py --csv final_frozen_pavement_dataset_v10.csv --output archival_run
```

The script uses the `_final` target columns and the current XGBoost protocol on
eight LOSO folds. It freezes inputs and settings before training and writes pooled
and macro metrics. It does not reconstruct the original fitted models or raw
geometry, and cannot isolate sample size from changes in grid and processing.
`--prepare-only` creates the frozen inputs without training. Use a new output
directory; the restricted input CSV is not included in this repository.

## Exact frozen-study adapter

Authors or authorized reviewers with the R6 archive can run:

```bash
python run.py import-r6 --source /path/to/IJPE_models_R6_R5_1 --output study_dataset
python run.py splits --dataset study_dataset
python run.py validate --dataset study_dataset
```

The adapter aligns profiles/provenance by patch ID, removes absolute XY columns and imports local crop extents. Regenerated outer and inner membership was checked against all 33 original frozen splits. No targets, features or model results are changed. Model states from R6 can be exported/replayed with the commands above. This route requires restricted inputs that are not in this repository.

## Configuration scope

The supplied geometry protocol fixes the 2 × 4 m windows, profile dimensions, support/guard thresholds and admissible component-width interval. These JSON fields document the protocol; unsupported changes now raise a descriptive error instead of being silently ignored. The network MLP widths and four outputs are likewise fixed. Parameters already consumed by the implementation, including the reference window/percentile and neural grouping/optimization settings, retain their existing behavior. Changing a supported parameter creates a different analysis and requires new outputs; it does not reproduce the published study. Raw assembly checks that completed sections and the assembled dataset use matching effective geometry configurations. Source-code changes create new checkpoint identities; use new output directories when upgrading.

`paired_comparison.py` compares the primary prediction seed 42 and requires one point budget per model. Its bootstrap seed is a separate quantity.

## Tests

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
python tests/prefilter_controls.py
python tests/geometry_controls.py
python engine/test_network.py
python demo.py --output integration_model
python raw_demo.py --output integration_raw
```

The regression tests cover zero-padded/numeric IDs, repeated source IDs, conflicting Z values, explicit block bounds, fractional buffers, duplicate split rejection and radius-dependent cache invalidation. Artificial controls also check gradients, permutation invariance, optimization, supported steps, two-level ambiguity, bin phases, clipping and height translation.

## Data and release metadata

The M-30 survey was supplied for research use and is not distributed because of restrictions on georeferencing strategic transport infrastructure during martial law in Ukraine. A derived benchmark and fitted weights are available for confidential editorial review through the authors. Their availability does not imply public access or permission to redistribute them.

The repository URL and reserved version DOI are recorded in `CITATION.cff`. After publication, verify the release and DOI links and insert the actual published identifiers into the manuscript, supplement, response and cover letter. Do not upload an author archive or generated survey outputs. The source package contains code, configurations and artificial controls only.

## License

MIT License; see `LICENSE`. Cite the software version and the associated article when available.

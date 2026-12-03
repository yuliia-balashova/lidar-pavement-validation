# 1.1.2-rc1 — 2026-11-30

- Reject unsupported edits to fixed geometry/architecture settings instead of silently ignoring them. Preserve the default numerical protocol.
- Carry the configured XGBoost primary seed into predictions, training status and exported model identity; reject inconsistent prediction seed metadata.
- Clarify neural-only CLI seed control and primary-only paired comparison.
- Add focused regression tests and a release-candidate verification checklist.
- This is a candidate pending the complete author-side XGBoost/demo check; no new field-performance results are claimed.

# Changes for prepared release 1.1.1

- Recorded completed processing of all nine real source LAS crops and joint input/split equivalence.
- Recorded saved-model inference on regenerated inputs and exact fresh XGBoost reproduction across all 33 splits.
- Clarified that the curvilinear phase control changes lower-cell origins, not window centres.
- Updated release metadata and verification documentation. Python implementations and numerical configurations are unchanged from 1.1.0.

# Changes for prepared release 1.1.0

- Added the source-LAS geometry pipeline, resumable section checkpoints, assembly,
  curvilinear control and a full artificial LAS example.
- Preserved section/window identifiers as strings, including leading zeros.
- Matched the study's inner-fold support rules (10 validation, 100 fitting windows).
- Required original crop bounds for blocked validation; inference is explicit.
- Rejected duplicate split identities and duplicate point identities within windows.
- Checked shared observations including absolute-height offsets when supplied.
- Fingerprinted point-group caches and neural resume states by inputs and code.
- Added fitted-model export, manifest validation and strict prediction replay.
- Added fixed-prediction paired section-bootstrap comparisons and an explicitly
  retrospective, tabular-only analysis of the recovered original cohort.
- Added regression tests and documented raw-data formats, private outputs and
  publication boundaries. Survey data and trained survey weights are not included.

Verification used the original study's saved models, a fresh XGBoost LOSO run,
an artificial full raw-data run and an artificial model-stage run. At that preliminary stage, a fresh execution of the nine real LAS files was
still pending; the completed source-file checks are recorded under 1.1.1 above.

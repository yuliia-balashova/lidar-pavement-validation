# Version 1.1.2 verification and candidate audit history

This candidate contains source, configurations and artificial software tests only. It does not include survey inputs, derived survey outputs or fitted survey weights. Version 1.1.2 is prepared from the locally tested candidate without changes to Python code, configurations or dependencies. The reserved software DOI is 10.5281/zenodo.24796320; reservation is not publication.

## Completed local author-side verification — 2026-12-02

Executed by Yuliia Balashova on Windows 10 (64-bit), Python 3.12.10. Evidence: the supplied `IJPE_check_reports.zip` containing environment.txt, test logs and JSON reports, together with the Python-version and pip-check screenshots. The reports were reviewed during release preparation on 2026-12-03; generated outputs are retained separately from the public source package.

- NumPy 2.3.5; SciPy 1.17.0; pandas 2.2.3; scikit-learn 1.8.0; XGBoost 3.4.1. `pip check` reported no broken requirements.
- All 13 regression tests passed; prefilter and geometry controls reported PASS.
- Neural control: 118 finite-difference checks; maximum relative error 9.123067024052745e-10; permutation invariance true; synthetic loss decreased from 6.846721649169922 to 9.809447192310472e-7.
- Model demo: five artificial sections, 485 windows; trained splits LOSO_S01, Random_42 and Blocked_b02_0.
- XGBoost: status completed; version 3.4.1; outer_splits 3; predictions_created true; replacement_model_used false.
- Replay: 12 fitted entries (six neural, three XGBoost, three ridge); 27 prediction groups; 2556 rows checked; maximum absolute prediction difference 0.0 with tolerance 1e-7; export_manifest_verified true. `new_training: false` refers only to the replay stage.
- Raw LAS demo: five artificial sections, 545 retained windows; full_raw_geometry_executed true; field_validation false.

These checks complete the candidate's required local all-model verification. They do not repeat the full field-data study. Final GitHub Actions on the release commit must still be inspected before creating the release. Publication status must be established from the actual GitHub Release and Zenodo record.

## Historical candidate audit (2026-11-30)

The following audit account describes the earlier environment and is retained for provenance. Its XGBoost limitation was subsequently resolved by the Windows run above.

## What changed

The numerical defaults and formulas are unchanged. Unsupported changes to fixed geometry thresholds/dimensions and network widths are rejected explicitly. Assembly rejects inconsistent effective geometry configurations. XGBoost predictions, training metadata and exported model identities use the actual configured primary seed. CLI `--seed` is documented as applying to neural models.

The geometry fix deliberately does not claim that arbitrary thresholds are configurable: changing them requires a consistent implementation and validation throughout preprocessing, targets, adapters and baselines. The raw strict rule continues to require every core span/IQR bin to pass; the original-rule fractions remain part of the frozen diagnostic protocol.

## Audit environment and completed checks

Audit date: 2026-11-30. Linux x86-64; Python 3.12.14; NumPy 2.3.5; SciPy 1.17.0; pandas 2.2.3; scikit-learn 1.8.0.

- Original version: 7 regression tests passed. Candidate: 13 regression tests passed.
- Geometry and low-return artificial controls passed in both versions.
- Neural control: 118 finite-difference checks, maximum relative error 7.898414006168863e-10; permutation invariant; optimization loss 6.846721172332764 to 9.809740504351794e-7.
- Original artificial LAS route completed five sections, 545 retained windows, assembly and split validation. Its curvilinear main, shifted, dense and paired grids completed.
- Original artificial model data comprised 485 windows. Baselines and both neural families trained on LOSO_S01, Random_42 and Blocked_b02_0. Saved-state replay checked 2272 rows from nine fitted entries (six neural, three ridge), with maximum absolute difference 0.0.
- Candidate baseline/neural training reproduced all 2272 original artificial prediction rows exactly, including missingness. Independent candidate replay also passed with maximum difference 0.0.
- Candidate assembly reproduced all 13 original artificial dataset files byte-for-byte.
- Candidate default raw ART01 reprocessing produced 109 windows; all 14 scientific-output files matched the original byte-for-byte. The completion fingerprint/timing file intentionally differs.

The candidate regression suite tests actual export metadata using deliberately non-fitted file fixtures. It does not pretend to train or replay XGBoost.

## Author-check procedure recorded at the candidate stage (now completed locally)

XGBoost was absent from the audit runtime, and its PyPI installation was blocked by network policy (HTTP 403). Version 3.4.1 exists; it was not replaced with another regressor. Therefore that Linux audit alone did not certify complete fresh all-model integration; the later Windows verification above completes the local check. Run the following in a clean environment with internet access, from this candidate's directory:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p 'test_*.py' -v
python tests/prefilter_controls.py
python tests/geometry_controls.py
python engine/test_network.py
python demo.py --output release_check_model
python raw_demo.py --output release_check_raw
```

Use new output directory names if they already exist. The model demo should finish with 485 windows, 12 fitted entries and 2556 replayed prediction rows; inspect `release_check_model/replayed/REPLAY_REPORT.json` and require successful replay. The raw demo should report five sections and 545 retained windows. These are artificial execution checks, not article performance results.

Once those commands pass, fill the actual repository URL and the reserved/published software DOI in CITATION.cff and synchronize release identifiers in the article. Do not retain the candidate version label if depositing a final 1.1.2 release: update VERSION, CITATION.cff, README and release notes consistently, then regenerate SHA256SUMS.txt. Do not upload test outputs or an author/private archive.

The historical real-LAS and study-model verification in VERIFICATION.md belongs to supplied version 1.1.1. It has not been independently repeated for this candidate on the original field LAS files or complete study weights.

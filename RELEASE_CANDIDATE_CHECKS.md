# Release candidate 1.1.2-rc1 verification

This candidate contains source, configurations and artificial software tests only. It does not include survey inputs, derived survey outputs or fitted survey weights. It has not been published or assigned a DOI.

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

## Required author check before publishing this candidate

XGBoost was absent from the audit runtime, and its PyPI installation was blocked by network policy (HTTP 403). Version 3.4.1 exists; it was not replaced with another regressor. Therefore a complete fresh all-model integration has not been certified by this audit. Run the following in a clean environment with internet access, from this candidate's directory:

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

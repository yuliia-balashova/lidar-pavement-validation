# Verification scope for candidate 1.1.2-rc1

The following table is the supplied historical verification record for version 1.1.1. It is not a claim that all historical study checks were rerun for this candidate. Candidate changes and required pre-release execution are described in `RELEASE_CANDIDATE_CHECKS.md`.

# Verification of prepared version 1.1.1

Checks performed on Linux/Python 3.12 with the pinned numerical libraries:

| Check | Result |
|---|---|
| Original outer and inner split membership | All 33 splits identical |
| Regression cases | Seven tests passed |
| Low-return filter and exact-window controls | Passed |
| Explicit neural derivatives | 118 checks; maximum relative error 7.90e-10 |
| Input permutation | Identical network outputs |
| Synthetic supervised optimization | Loss decreased from 6.8467 to 9.81e-7 |
| Artificial model-stage integration | 485 windows, 12 fitted entries, 2556 prediction rows; exact replay |
| Artificial raw-LAS integration | Five sections, 545 windows; geometry, assembly and split validation completed |
| Artificial curvilinear integration | Principal, shifted, dense and paired straight grids completed |
| Study saved-model replay | 212 fitted entries, 108800 rows; maximum difference 5.55e-17 |
| Fresh XGBoost selection and refitting from rebuilt real inputs | All 33 folds, 10200 prediction rows; exact agreement |
| Real source-LAS reconstruction | Nine crops, 12174433 points; 1700 windows from eight sections reproduced |
| Real curvilinear sensitivity | All four grids and their exclusion decisions reproduced |
| Joint raw-derived inputs and partitions | Exact profiles, sampled arrays, point identities and all 33 outer/inner splits |
| Saved states on rebuilt real inputs | 212 fitted entries, 108800 rows; maximum difference 9.58 × 10⁻¹³ |
| Recovered original table adapter | Same model inputs and all eight splits as executed archival sensitivity |

The saved-model check reloads fitted states; it is not fresh neural training.
Artificial controls establish software execution, not field accuracy. All nine
real source LAS files were subsequently supplied and reprocessed. The original
training protocol and regenerated-input protocol retained separate identities;
input equivalence was checked explicitly before applying saved models.
Floating-point feature/descriptor comparisons used atol=1e-10 and rtol=1e-9;
all sampled arrays and full profiles matched exactly. Final acceptance required
the maximum absolute prediction difference to be at most 1e-10 in the respective
SI units, tighter than the replay command default of 1e-7.
Fresh training covers all 33 XGBoost folds; a new full neural training run
was not performed. Version 1.1.1 updates release metadata and documentation;
its executable Python and numerical configuration files are unchanged.
The CI workflow is supplied for future repository execution; a hosted CI run is
not claimed. The public package contains no raw survey, derived survey table or
trained survey weights. See the accompanying manuscript for scientific results.

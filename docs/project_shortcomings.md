# Project Shortcomings — Coal Blend Optimizer

> **Note:** development log from the original project, kept for the reasoning trail. That version had a real-data ingestion path, which is not in this repository. `src/preprocessing.py` was replaced by `src/augmentation.py`, `src/synthetic_targets.py` and `src/generate_synthetic_base.py`. Current metrics are in the README.

> **Source:** Code review by Claude · 9 July 2026  
> **Update:** 10 July 2026 — All correctness and model metrics contamination issues addressed.

---

## 🟢 Resolved — Correctness & Metrics Contamination Issues

### 1. SLSQP is a no-op on the XGBoost prediction surface
- **Status**: ✅ **Resolved**
- **Action**: Rewrote `optimize_blend` in `src/optimizer.py` to use `scipy.optimize.differential_evolution`. Simplex sum-to-1 constraint is structural by using simplex triangular mapping. Added a penalty term ($P = 1e4$) for operational limit violations. Added `"grid"` search for dense simplex sweep (step 0.005 for two-way, 0.01 for three-way) as verification.
- **Verification**: two-way and three-way differential-evolution results were checked against an exhaustive grid search and matched within tolerance (`tests/test_optimizer_correctness.py`).


### 2. Multi-start selector ignores objective in two-way mode
- **Status**: ✅ **Resolved**
- **Action**: Completely replaced the SLSQP multi-start loop with the `differential_evolution` global optimizer, which correctly minimizes/maximizes the true objective combined with the constraint penalties.

### 3. Augmented rows contaminate the evaluation set
- **Status**: ✅ **Resolved**
- **Action**: Write the base rows (`merged_dataset.csv`) and base + augmented rows (`training_dataset.csv`) separately, and report test metrics on base rows and augmented rows separately. This repo goes further: the test set is a held-out time period, and its augmented rows are generated only from that period's base rows.

### 4. Sensitivity sweep ignores Extended mode
- **Status**: ✅ **Resolved**
- **Action**: Updated `dashboard/pages/1_Optimizer.py` to hold `fsa_fraction` constant at the optimized value when in Extended mode, sweeping petcoke fraction over the remaining `(1 - w_fsa)` share.
- **Verification**: Added an in-code assertion ensuring the optimal point sits exactly on the swept curve:
  ```python
  assert abs(shc_at_opt_check - shc_pred) < 1e-4
  ```

### 5. Code cleanups and fixes
- **Status**: ✅ **Resolved**
- **Action**:
  - Deleted the shadowed 3-argument definition of `compute_blend_properties` in `src/features.py`.
  - Removed duplicate imports in `src/preprocessing.py` and `src/model.py`.
  - Built synthetic columns in `src/preprocessing.py` via a dict to avoid `PerformanceWarning: DataFrame is highly fragmented` warnings.
  - Wired app stats in `dashboard/app.py` to dynamically read from `models/metrics.json`.
  - Appended `pytest>=8.0` to `requirements.txt`.

# Walkthrough — Changes Completed

> **Note:** development log from the original project, kept for the reasoning trail. That version had a real-data ingestion path, which is not in this repository. `src/preprocessing.py` was replaced by `src/augmentation.py`, `src/synthetic_targets.py` and `src/generate_synthetic_base.py`. Current metrics are in the README.

All modifications outlined in the approved implementation plan have been completed and verified.

## Summary of Changes

### 1. Operational Input Parameter Swapping
The model features have been successfully migrated from `real_ratio` (coal/clinker ratio) and `avg_tyre_temp` (tyre temperature) to:
- **Coal Feed Rate in Kiln (TPH)** (`coal_feed_rate_tph`)
- **Kiln RPM** (`kiln_rpm`)
- **Preheater (PH) Fan Speed (RPM)** (`ph_fan_speed`)

These changes are implemented across:
- [features.py](../src/features.py): Updated model feature columns.
- [preprocessing.py](../src/preprocessing.py): 
  - Switched the model inputs to the new operating-point variables.
  - Re-derived synthetic target variable equations (SHC and Free Lime) to relate to the new features.
  - Updated synthetic FSA three-way blend data augmentation to match the new features.
- [optimizer.py](../src/optimizer.py): Updated feature array construction for XGBoost prediction.
- [1_Optimizer.py](../dashboard/pages/1_Optimizer.py): Sidebar inputs changed to Coal Feed Rate, Kiln RPM, and PH Fan Speed. Sensitivity sweeps and report outputs updated.
- [2_Synthetic_Time_Series.py](../dashboard/pages/2_Synthetic_Time_Series.py): Subplots and heatmaps updated to display and correlate the new operational features.
- [3_Model_Performance.py](../dashboard/pages/3_Model_Performance.py): Feature importance labels updated.

### 2. Pricing Integration (₹/ton)
- Changed cost unit labels and methodology explanation from USD ($) to Rupees (₹) in [1_Optimizer.py](../dashboard/pages/1_Optimizer.py) and [config.yaml](../configs/config.yaml).
- Set typical Rupee pricing defaults: FSA Coal at ₹3,500/ton, US Coal at ₹9,500/ton, Petcoke at ₹13,000/ton.
- Scaled up the solver penalty parameter `P` from `1e4` to `1e6` in [optimizer.py](../src/optimizer.py) to prevent the cost minimizer from violating constraints to achieve Rupee-scale savings.

### 3. Pytest and Bug Fixes
- Updated mock configs and inputs in [test_optimizer_correctness.py](../tests/test_optimizer_correctness.py).
- Fixed the dashboard train/test metrics chart bug where `metrics["shc"]["test_r2"]` was referenced instead of `test_r2_overall` in [3_Model_Performance.py](../dashboard/pages/3_Model_Performance.py).

---

## Verification Results

### Preprocessing & Model Training
The entire pipeline was successfully executed:
1. Preprocessing compiled successfully and generated new clean datasets.
2. The SHC and Free Lime XGBoost models were trained and saved successfully (current metrics: see README).

### Unit Tests
Running Pytest completed successfully:
```bash
$ .venv/bin/python -m pytest tests/test_optimizer_correctness.py -v
=========================== 2 passed in 5.83s ===========================
```
Both `test_optimizer_correctness` and `test_optimizer_cost_minimization` passed under the new operational parameters and INR pricing.

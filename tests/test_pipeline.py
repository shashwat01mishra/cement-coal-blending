import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_config
from src.synthetic_quality import generate_coal_quality
from src.model import load_model
from src.optimizer import optimize_blend, evaluate_constraints


def test_synthetic_quality_generation():
    """Test synthetic quality generation logic and Proximate sum condition."""
    dates = pd.Series(["11.06.2024 00:00", "12.06.2024 00:00"])
    df_quality = generate_coal_quality(dates, seed=42)
    
    assert len(df_quality) == 2
    assert "fsa_gcv" in df_quality.columns
    assert "us_ash" in df_quality.columns
    assert "petcoke_moisture" in df_quality.columns
    
    # Enforce Proximate sum check
    # Ash% + Moisture% + VM% + FC% should be exactly 100.0
    for prefix in ["fsa_", "us_", "petcoke_"]:
        for i in range(len(df_quality)):
            ash = df_quality.loc[i, f"{prefix}ash"]
            moist = df_quality.loc[i, f"{prefix}moisture"]
            vm = df_quality.loc[i, f"{prefix}vm"]
            fc = df_quality.loc[i, f"{prefix}fc"]
            
            assert np.isclose(ash + moist + vm + fc, 100.0)


def test_optimizer_original_and_extended_modes():
    """Test optimizer SLSQP convergence and output structure in both modes."""
    # Load config
    config_path = PROJECT_ROOT / "configs" / "config.yaml"
    config = load_config(config_path)
    
    # Load models
    try:
        model_shc = load_model(PROJECT_ROOT / "models" / "xgboost_heat.pkl")
        model_fl = load_model(PROJECT_ROOT / "models" / "xgboost_freelime.pkl")
        models = {"shc": model_shc, "freelime": model_fl}
    except Exception as e:
        pytest.skip(f"Models are not trained yet, skipping optimizer test: {e}")

    # Set up test props
    fsa_props = {"gcv": 4000.0, "ash": 38.0, "moisture": 11.0}
    us_props = {"gcv": 6300.0, "ash": 12.0, "moisture": 8.0}
    petcoke_props = {"gcv": 8000.0, "ash": 0.5, "moisture": 1.5}
    
    
    # 1. Test Original Mode (Two-way blend: US Coal vs Petcoke)
    # Here, fsa_props acts as US Coal, and imported_props acts as Petcoke
    res_orig = optimize_blend(
        model=models,
        fsa_props=us_props,
        imported_props=petcoke_props,
        config=config,
        objective="minimize_shc"
    )
    
    assert res_orig["fsa_fraction"] == 0.0
    assert 0.0 <= res_orig["us_fraction"] <= 1.0
    assert 0.0 <= res_orig["petcoke_fraction"] <= 1.0
    assert np.isclose(res_orig["us_fraction"] + res_orig["petcoke_fraction"], 1.0)
    assert "predicted_shc" in res_orig
    assert "predicted_free_lime" in res_orig

    # 2. Test Extended Mode (Three-way blend: FSA + US Coal + Petcoke)
    imported_props_three = {
        "us": us_props,
        "petcoke": petcoke_props
    }
    res_ext = optimize_blend(
        model=models,
        fsa_props=fsa_props,
        imported_props=imported_props_three,
        config=config,
        objective="maximize_fsa"
    )
    
    assert 0.0 <= res_ext["fsa_fraction"] <= 1.0
    assert 0.0 <= res_ext["us_fraction"] <= 1.0
    assert 0.0 <= res_ext["petcoke_fraction"] <= 1.0
    assert np.isclose(res_ext["fsa_fraction"] + res_ext["us_fraction"] + res_ext["petcoke_fraction"], 1.0)
    assert "predicted_shc" in res_ext
    assert "predicted_free_lime" in res_ext

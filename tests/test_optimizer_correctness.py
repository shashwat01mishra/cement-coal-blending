import sys
from pathlib import Path
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.model import load_model
from src.optimizer import optimize_blend

def test_optimizer_correctness():
    config = {
        "operational_limits": {
            "shc_max": 850.0,
            "free_lime_max": 2.0
        },
        "coal_feed_rate_tph": 16.0,
        "kiln_rpm": 3.5,
        "ph_fan_speed": 650.0
    }
    
    fsa_props = {"gcv": 4000.0, "ash": 38.0, "moisture": 11.0}
    us_props = {"gcv": 6300.0, "ash": 12.0, "moisture": 8.0}
    pet_props = {"gcv": 8000.0, "ash": 0.5, "moisture": 1.5}
    
    models = {
        "shc": load_model(PROJECT_ROOT / "models" / "xgboost_heat.pkl"),
        "freelime": load_model(PROJECT_ROOT / "models" / "xgboost_freelime.pkl")
    }
    
    # 1. Two-way blend optimization
    res_2way_de = optimize_blend(
        model=models,
        fsa_props=us_props,
        imported_props=pet_props,
        config=config,
        objective="minimize_shc",
        method="differential_evolution"
    )
    
    res_2way_grid = optimize_blend(
        model=models,
        fsa_props=us_props,
        imported_props=pet_props,
        config=config,
        objective="minimize_shc",
        method="grid"
    )
    
    # Assert Two-way predictions from DE and Grid are close
    print("\nTwo-way DE Result:", res_2way_de)
    print("Two-way Grid Result:", res_2way_grid)
    assert abs(res_2way_de["predicted_shc"] - res_2way_grid["predicted_shc"]) <= 5.0
    assert res_2way_de["predicted_free_lime"] <= 2.05
    assert res_2way_de["predicted_shc"] <= 855.0
    
    # 2. Three-way blend optimization
    res_3way_de = optimize_blend(
        model=models,
        fsa_props=fsa_props,
        imported_props={"us": us_props, "petcoke": pet_props},
        config=config,
        objective="maximize_fsa",
        method="differential_evolution"
    )
    
    res_3way_grid = optimize_blend(
        model=models,
        fsa_props=fsa_props,
        imported_props={"us": us_props, "petcoke": pet_props},
        config=config,
        objective="maximize_fsa",
        method="grid"
    )
    
    # Assert Three-way predictions from DE and Grid are close
    print("\nThree-way DE Result:", res_3way_de)
    print("Three-way Grid Result:", res_3way_grid)
    assert abs(res_3way_de["fsa_fraction"] - res_3way_grid["fsa_fraction"]) <= 0.05
    assert res_3way_de["predicted_free_lime"] <= 2.05
    assert res_3way_de["predicted_shc"] <= 855.0


def test_optimizer_cost_minimization():
    config = {
        "operational_limits": {
            "shc_max": 850.0,
            "free_lime_max": 2.0
        },
        "coal_feed_rate_tph": 16.0,
        "kiln_rpm": 3.5,
        "ph_fan_speed": 650.0,
        "fuel_prices": {
            "fsa": 3500.0,
            "us": 9500.0,
            "petcoke": 13000.0
        }
    }
    
    fsa_props = {"gcv": 4000.0, "ash": 38.0, "moisture": 11.0}
    us_props = {"gcv": 6300.0, "ash": 12.0, "moisture": 8.0}
    pet_props = {"gcv": 8000.0, "ash": 0.5, "moisture": 1.5}
    
    models = {
        "shc": load_model(PROJECT_ROOT / "models" / "xgboost_heat.pkl"),
        "freelime": load_model(PROJECT_ROOT / "models" / "xgboost_freelime.pkl")
    }
    
    # 1. Two-way Cost Minimization
    res_2way_de = optimize_blend(
        model=models,
        fsa_props=us_props,
        imported_props=pet_props,
        config=config,
        objective="minimize_cost",
        method="differential_evolution"
    )
    res_2way_grid = optimize_blend(
        model=models,
        fsa_props=us_props,
        imported_props=pet_props,
        config=config,
        objective="minimize_cost",
        method="grid"
    )
    print("\nTwo-way Cost DE Result:", res_2way_de)
    print("Two-way Cost Grid Result:", res_2way_grid)
    
    assert abs(res_2way_de["blend_cost"] - res_2way_grid["blend_cost"]) <= 50.0
    assert res_2way_de["predicted_free_lime"] <= 2.05
    assert res_2way_de["predicted_shc"] <= 855.0
    
    # 2. Three-way Cost Minimization
    res_3way_de = optimize_blend(
        model=models,
        fsa_props=fsa_props,
        imported_props={"us": us_props, "petcoke": pet_props},
        config=config,
        objective="minimize_cost",
        method="differential_evolution"
    )
    res_3way_grid = optimize_blend(
        model=models,
        fsa_props=fsa_props,
        imported_props={"us": us_props, "petcoke": pet_props},
        config=config,
        objective="minimize_cost",
        method="grid"
    )
    print("\nThree-way Cost DE Result:", res_3way_de)
    print("Three-way Cost Grid Result:", res_3way_grid)
    
    assert abs(res_3way_de["blend_cost"] - res_3way_grid["blend_cost"]) <= 50.0
    assert res_3way_de["predicted_free_lime"] <= 2.05
    assert res_3way_de["predicted_shc"] <= 855.0

    # 3. Monotonicity check (bump Petcoke price by ₹2000, assert us_fraction doesn't decrease)
    config_bumped = config.copy()
    config_bumped["fuel_prices"] = {
        "fsa": 3500.0,
        "us": 9500.0,
        "petcoke": 15000.0  # Bumped petcoke from 13000 to 15000
    }
    
    res_3way_bumped = optimize_blend(
        model=models,
        fsa_props=fsa_props,
        imported_props={"us": us_props, "petcoke": pet_props},
        config=config_bumped,
        objective="minimize_cost",
        method="differential_evolution"
    )
    
    print("\nThree-way Cost DE (Bumped Petcoke Price) Result:", res_3way_bumped)
    
    # Because petcoke is more expensive, the optimizer should choose to use at least as much US coal as before
    assert res_3way_bumped["us_fraction"] >= res_3way_de["us_fraction"] - 1e-5


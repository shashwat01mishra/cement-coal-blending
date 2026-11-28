"""Optimize FSA/imported coal blend ratio under operational constraints."""

from typing import Any

from sklearn.base import BaseEstimator


import numpy as np
from scipy.optimize import minimize, differential_evolution
from sklearn.base import BaseEstimator
from typing import Any, Union, Dict


def evaluate_constraints(
    predictions: dict[str, float],
    config: dict[str, Any],
) -> dict[str, bool]:
    """Check whether predicted outcomes satisfy operational limits.

    Args:
        predictions: Dict of predicted kiln outcomes (free_lime, shc, etc.).
        config: Configuration with operational_limits section.

    Returns:
        Dict mapping constraint names to pass/fail booleans.
    """
    limits = config.get("operational_limits", {})
    shc_max = limits.get("shc_max", 850.0)
    free_lime_max = limits.get("free_lime_max", 2.0)
    
    shc_val = predictions.get("shc", 0.0)
    fl_val = predictions.get("free_lime", 0.0)
    
    return {
        "shc_ok": shc_val <= shc_max,
        "free_lime_ok": fl_val <= free_lime_max,
        "all_met": (shc_val <= shc_max) and (fl_val <= free_lime_max)
    }


def optimize_blend(
    model: Union[BaseEstimator, Dict[str, BaseEstimator]],
    fsa_props: dict[str, float],
    imported_props: dict[str, Any],
    config: dict[str, Any],
    objective: str = "maximize_fsa",
    method: str = "differential_evolution",
) -> dict[str, Any]:
    """Find the optimal blend fractions that satisfy quality and operational constraints.

    Supports:
      1. Original Mode (Two-way blend: US Coal vs Petcoke) to minimize SHC.
      2. Extended Mode (Three-way blend: FSA + US Coal + Petcoke) to maximize FSA fraction.

    Args:
        model: A dictionary containing 'shc' and 'freelime' models.
        fsa_props: Property dict for FSA coal (gcv, ash, moisture).
        imported_props: Property dict for imported coal. For three-way blend, this 
                        must be a dict containing 'us' and 'petcoke' property dicts.
        config: Configuration with operational_limits and blend_constraints.
        objective: Optimization objective ('maximize_fsa' or 'minimize_shc').
        method: Optimization method ('differential_evolution' or 'grid').

    Returns:
        Dict with optimal fractions, predicted outcomes, and constraint status.
    """
    # 1. Unpack models
    if isinstance(model, dict):
        model_shc = model.get("shc")
        model_fl = model.get("freelime")
    else:
        from src.model import load_model
        from pathlib import Path
        model_shc = model
        model_fl = load_model(Path(__file__).resolve().parent.parent / "models" / "xgboost_freelime.pkl")

    # 2. Extract operational parameters
    limits = config.get("operational_limits", {})
    shc_max = limits.get("shc_max", 850.0)
    free_lime_max = limits.get("free_lime_max", 2.0)
    
    coal_feed_rate_tph = config.get("coal_feed_rate_tph", 16.0)
    kiln_rpm = config.get("kiln_rpm", 3.5)
    ph_fan_speed = config.get("ph_fan_speed", 650.0)

    # Extract fuel prices for cost objective (in ₹/ton)
    prices = config.get("fuel_prices", {})
    price_fsa = prices.get("fsa", 3500.0)
    price_us = prices.get("us", 9500.0)
    price_pet = prices.get("petcoke", 13000.0)

    # 3. Determine if three-way blend (Extended Mode) or two-way blend (Original Mode)
    is_three_way = ("us" in imported_props) and ("petcoke" in imported_props)
    
    if is_three_way:
        us_props = imported_props["us"]
        petcoke_props = imported_props["petcoke"]
    else:
        us_props = fsa_props
        petcoke_props = imported_props

    # Helper to compute blended properties
    def get_blend_features(w):
        if is_three_way:
            w_fsa, w_us, w_pet = w[0], w[1], w[2]
            blend_gcv = fsa_props["gcv"] * w_fsa + us_props["gcv"] * w_us + petcoke_props["gcv"] * w_pet
            blend_ash = fsa_props["ash"] * w_fsa + us_props["ash"] * w_us + petcoke_props["ash"] * w_pet
            blend_moist = fsa_props["moisture"] * w_fsa + us_props["moisture"] * w_us + petcoke_props["moisture"] * w_pet
        else:
            w_us, w_pet = w[0], w[1]
            blend_gcv = us_props["gcv"] * w_us + petcoke_props["gcv"] * w_pet
            blend_ash = us_props["ash"] * w_us + petcoke_props["ash"] * w_pet
            blend_moist = us_props["moisture"] * w_us + petcoke_props["moisture"] * w_pet
        return np.array([[coal_feed_rate_tph, kiln_rpm, ph_fan_speed, blend_gcv, blend_ash, blend_moist]])

    P = 1e6

    # 4. Optimization
    if method == "differential_evolution":
        def de_objective(x):
            if is_three_way:
                w_fsa = x[0]
                w_us = (1.0 - w_fsa) * x[1]
                w_pet = 1.0 - w_fsa - w_us
                w = np.array([w_fsa, w_us, w_pet])
            else:
                w_us = x[0]
                w_pet = 1.0 - w_us
                w = np.array([w_us, w_pet])

            feats = get_blend_features(w)
            pred_shc = float(model_shc.predict(feats)[0])
            pred_fl = float(model_fl.predict(feats)[0])
            
            penalty = P * max(0, pred_shc - shc_max)**2 + P * max(0, pred_fl - free_lime_max)**2
            
            if objective == "minimize_cost":
                if is_three_way:
                    cost = w_fsa * price_fsa + w_us * price_us + w_pet * price_pet
                else:
                    cost = w_us * price_us + w_pet * price_pet
                return cost + penalty
            else:
                if is_three_way:
                    return -w_fsa + penalty
                else:
                    return pred_shc + penalty

        if is_three_way:
            bounds = [(0.0, 1.0), (0.0, 1.0)]
        else:
            bounds = [(0.0, 1.0)]

        res = differential_evolution(
            de_objective,
            bounds=bounds,
            seed=42,
            tol=1e-6,
            maxiter=200
        )
        
        best_x = res.x
        if is_three_way:
            w_fsa = best_x[0]
            w_us = (1.0 - w_fsa) * best_x[1]
            w_pet = 1.0 - w_fsa - w_us
            best_w = np.array([w_fsa, w_us, w_pet])
        else:
            w_us = best_x[0]
            w_pet = 1.0 - w_us
            best_w = np.array([w_us, w_pet])
            
    elif method == "grid":
        if is_three_way:
            best_val = np.inf
            best_w = np.array([0.0, 0.5, 0.5])
            for fsa_val in np.linspace(0.0, 1.0, 101):
                max_us = 1.0 - fsa_val
                n_us_steps = int(np.round(max_us / 0.01)) + 1
                if n_us_steps > 0:
                    for us_val in np.linspace(0.0, max_us, n_us_steps):
                        pet_val = 1.0 - fsa_val - us_val
                        pet_val = max(0.0, pet_val)
                        w = np.array([fsa_val, us_val, pet_val])
                        
                        feats = get_blend_features(w)
                        pred_shc = float(model_shc.predict(feats)[0])
                        pred_fl = float(model_fl.predict(feats)[0])
                        penalty = P * max(0, pred_shc - shc_max)**2 + P * max(0, pred_fl - free_lime_max)**2
                        
                        if objective == "minimize_cost":
                            cost = fsa_val * price_fsa + us_val * price_us + pet_val * price_pet
                            val = cost + penalty
                        else:
                            val = -fsa_val + penalty
                        if val < best_val:
                            best_val = val
                            best_w = w
        else:
            best_val = np.inf
            best_w = np.array([0.5, 0.5])
            for us_val in np.linspace(0.0, 1.0, 201):
                pet_val = 1.0 - us_val
                w = np.array([us_val, pet_val])
                
                feats = get_blend_features(w)
                pred_shc = float(model_shc.predict(feats)[0])
                pred_fl = float(model_fl.predict(feats)[0])
                penalty = P * max(0, pred_shc - shc_max)**2 + P * max(0, pred_fl - free_lime_max)**2
                
                if objective == "minimize_cost":
                    cost = us_val * price_us + pet_val * price_pet
                    val = cost + penalty
                else:
                    val = pred_shc + penalty
                if val < best_val:
                    best_val = val
                    best_w = w
    else:
        raise ValueError(f"Unknown optimization method: {method}")

    # 5. Format results
    best_w = np.clip(best_w, 0.0, 1.0)
    best_w = best_w / np.sum(best_w)
    
    feats = get_blend_features(best_w)
    pred_shc = float(model_shc.predict(feats)[0])
    pred_fl = float(model_fl.predict(feats)[0])
    
    predictions = {"shc": pred_shc, "free_lime": pred_fl}
    met_status = evaluate_constraints(predictions, config)

    if is_three_way:
        blend_cost = float(best_w[0] * price_fsa + best_w[1] * price_us + best_w[2] * price_pet)
        result = {
            "fsa_fraction": float(best_w[0]),
            "us_fraction": float(best_w[1]),
            "petcoke_fraction": float(best_w[2]),
            "predicted_shc": pred_shc,
            "predicted_free_lime": pred_fl,
            "constraints_met": met_status["all_met"],
            "shc_ok": met_status["shc_ok"],
            "free_lime_ok": met_status["free_lime_ok"],
            "success": bool(met_status["all_met"]),
            "blend_cost": blend_cost
        }
    else:
        blend_cost = float(best_w[0] * price_us + best_w[1] * price_pet)
        result = {
            "fsa_fraction": 0.0,
            "us_fraction": float(best_w[0]),
            "petcoke_fraction": float(best_w[1]),
            "predicted_shc": pred_shc,
            "predicted_free_lime": pred_fl,
            "constraints_met": met_status["all_met"],
            "shc_ok": met_status["shc_ok"],
            "free_lime_ok": met_status["free_lime_ok"],
            "success": bool(met_status["all_met"]),
            "blend_cost": blend_cost
        }
    return result



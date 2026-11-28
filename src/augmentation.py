"""Synthetic three-way (FSA + US coal + petcoke) blend rows.

The base dataset only contains two-way US coal / petcoke blends (blend ash up to
about 16 %). XGBoost cannot extrapolate beyond its training range, so without
these rows it would predict low SHC and free lime for a 100 % FSA blend
(ash around 38 %) and the optimizer would call that blend feasible. These rows
cover the full FSA ash range so the model sees high-ash blends before it is asked
to optimise over them.
"""

import numpy as np
import pandas as pd

from src import synthetic_targets as st


def augment_with_fsa_blends(df_base: pd.DataFrame, n_rows: int, seed: int) -> pd.DataFrame:
    """Generate synthetic three-way blend rows.

    Operating-point values (coal feed, kiln rpm, fan speed, tyre temperature,
    coal-to-clinker ratio) are resampled from ``df_base``. Pass only the rows of
    one split (train or test) so augmented rows never reuse values from the other.

    Args:
        df_base: Synthetic base rows to resample operating-point values from.
        n_rows:  Number of rows to generate.
        seed:    Random seed.

    Returns:
        DataFrame with the same key columns as the base rows and ``_augmented=True``.
    """
    rng = np.random.default_rng(seed)

    def resample(col: str) -> np.ndarray:
        return rng.choice(df_base[col].dropna().values, size=n_rows)

    coal_feed_rates = resample("coal_feed_rate_tph")
    kiln_rpms = resample("kiln_rpm")
    ph_fan_speeds = resample("ph_fan_speed")
    avg_tyre_temps = resample("avg_tyre_temp")
    real_ratios = resample("real_ratio")

    # FSA (Indian) coal quality, Ministry of Coal grade ranges (see synthetic_quality.py)
    fsa_gcv = rng.uniform(3200, 4800, n_rows)
    fsa_ash = rng.uniform(25.0, 42.0, n_rows)
    fsa_moisture = rng.uniform(7.0, 13.0, n_rows)

    # US coal and petcoke quality, same ranges as synthetic_quality.py
    us_gcv = rng.uniform(6000, 7000, n_rows)
    us_ash = rng.uniform(9.0, 15.0, n_rows)
    us_moisture = rng.uniform(5.0, 11.0, n_rows)

    pet_gcv = rng.uniform(7800, 8500, n_rows)
    pet_ash = rng.uniform(0.3, 2.0, n_rows)
    pet_moisture = rng.uniform(0.5, 3.0, n_rows)

    # Blend fractions that sum to 1: FSA 10-80 %, remainder split between US coal and petcoke
    w_fsa = rng.uniform(0.10, 0.80, n_rows)
    split = rng.uniform(0.3, 0.7, n_rows)
    w_us = (1.0 - w_fsa) * split
    w_pet = (1.0 - w_fsa) * (1.0 - split)

    blend_gcv = fsa_gcv * w_fsa + us_gcv * w_us + pet_gcv * w_pet
    blend_ash = fsa_ash * w_fsa + us_ash * w_us + pet_ash * w_pet
    blend_moisture = fsa_moisture * w_fsa + us_moisture * w_us + pet_moisture * w_pet

    shc = st.shc(coal_feed_rates, kiln_rpms, ph_fan_speeds, blend_ash, blend_gcv, rng)
    free_lime = st.free_lime(coal_feed_rates, kiln_rpms, ph_fan_speeds, blend_ash, blend_gcv, rng)

    return pd.DataFrame({
        "coal_feed_rate_tph": coal_feed_rates,
        "kiln_rpm": kiln_rpms,
        "ph_fan_speed": ph_fan_speeds,
        "blend_gcv": blend_gcv,
        "blend_ash": blend_ash,
        "blend_moisture": blend_moisture,
        "avg_tyre_temp": avg_tyre_temps,
        "real_ratio": real_ratios,
        "shc": shc,
        "free_lime": free_lime,
        "fsa_fraction": w_fsa,
        "us_fraction": w_us,
        "petcoke_fraction": w_pet,
        "_augmented": True,
    })

"""Feature engineering for coal blend optimization."""

import pandas as pd



def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Construct model input features from raw blend records.

    Args:
        df: DataFrame of blend records with coal properties.

    Returns:
        Feature matrix for model training or inference.
    """
    cols = get_feature_columns()
    return df[cols].copy()


def get_feature_columns() -> list[str]:
    """Return the ordered list of feature column names used by the model.

    Features:
      coal_feed_rate_tph - kiln coal feed rate, t/h (synthetic)
      kiln_rpm           - kiln speed, rpm (synthetic)
      ph_fan_speed       - preheater fan speed, rpm (synthetic)
      blend_gcv          - weighted-average GCV of the coal mix (synthetic).
      blend_ash          - weighted-average ash % of the coal mix (synthetic).
      blend_moisture     - weighted-average moisture % of the coal mix (synthetic).

    Returns:
        List of feature column names.
    """
    return ["coal_feed_rate_tph", "kiln_rpm", "ph_fan_speed", "blend_gcv", "blend_ash", "blend_moisture"]


def compute_blend_properties(
    fsa_fraction: float,
    us_fraction: float,
    petcoke_fraction: float,
    us_props: dict,
    petcoke_props: dict,
    fsa_props: dict | None = None,
) -> dict:
    """Compute weighted-average blend properties for a three-way (or two-way) blend.

    Signature is compatible with the dashboard sensitivity sweep.
    For two-way mode, pass fsa_fraction=0.0 and fsa_props=None.

    Args:
        fsa_fraction:     Weight fraction of FSA coal (0.0 for two-way mode).
        us_fraction:      Weight fraction of US coal.
        petcoke_fraction: Weight fraction of Petcoke.
        us_props:         Dict with keys 'gcv', 'ash', 'moisture'.
        petcoke_props:    Dict with keys 'gcv', 'ash', 'moisture'.
        fsa_props:        Dict with keys 'gcv', 'ash', 'moisture' (defaults to zeros).

    Returns:
        Dict with keys 'blend_gcv', 'blend_ash', 'blend_moisture'.
    """
    if fsa_props is None:
        fsa_props = {"gcv": 0.0, "ash": 0.0, "moisture": 0.0}

    blend_gcv = (
        fsa_props.get("gcv", 0.0) * fsa_fraction
        + us_props.get("gcv", 0.0) * us_fraction
        + petcoke_props.get("gcv", 0.0) * petcoke_fraction
    )
    blend_ash = (
        fsa_props.get("ash", 0.0) * fsa_fraction
        + us_props.get("ash", 0.0) * us_fraction
        + petcoke_props.get("ash", 0.0) * petcoke_fraction
    )
    blend_moisture = (
        fsa_props.get("moisture", 0.0) * fsa_fraction
        + us_props.get("moisture", 0.0) * us_fraction
        + petcoke_props.get("moisture", 0.0) * petcoke_fraction
    )
    return {"blend_gcv": blend_gcv, "blend_ash": blend_ash, "blend_moisture": blend_moisture}



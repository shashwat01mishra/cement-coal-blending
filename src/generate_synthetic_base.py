"""Generate the project's fully synthetic datasets.

Writes two files to data/processed/:

- merged_dataset.csv   : N_DAYS synthetic daily rows (two-way US coal / petcoke blends)
- training_dataset.csv : those rows plus N_AUG synthetic three-way FSA blend rows

Each row carries a ``split`` column. The last ``test_size`` fraction of days (by
date) is the test period. The train period is further cut into N_TRAIN_BLOCKS
contiguous time blocks (``block`` column, 0 = earliest; test rows get -1) for
time-series cross-validation. Augmented rows are generated separately for every
block and for the test period, resampling operating-point values only from that
block's base rows, so no row borrows values from a later block or from the test
period.

Nothing here reads external data. Every distribution below is a round,
illustrative choice, not a plant measurement.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import synthetic_targets as st
from src.augmentation import augment_with_fsa_blends
from src.data_loader import load_config
from src.synthetic_quality import generate_coal_quality

N_DAYS = 730            # two years of synthetic days
N_AUG = 800             # synthetic three-way FSA blend rows
SEED_BASE = 101
SEED_QUALITY = 42
SEED_TARGETS = 0
SEED_AUG_TRAIN = 7      # block b of the train period uses SEED_AUG_TRAIN + 100*b
SEED_AUG_TEST = 8
N_TRAIN_BLOCKS = 5      # contiguous time blocks in the train period, used for time-series CV


def generate_base_operational(n_days: int, seed: int) -> pd.DataFrame:
    """Synthetic daily kiln operating data. All values are illustrative."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=n_days, freq="D")

    clinker_prod = np.clip(rng.normal(2500, 250, n_days), 1500, 3500)          # t/day
    coal_feed_rate_tph = np.clip(rng.normal(16.0, 2.0, n_days), 8, 28)         # t/h
    kiln_rpm = np.clip(rng.normal(3.5, 0.25, n_days), 2.8, 4.2)
    ph_fan_speed = np.clip(rng.normal(650, 60, n_days), 450, 850)              # rpm
    avg_tyre_temp = np.clip(rng.normal(95, 12, n_days), 60, 140)               # °C

    us_coal_tph = np.clip(rng.normal(220, 30, n_days), 100, 350)
    petcoke_tph = np.clip(rng.normal(70, 15, n_days), 20, 150)

    real_ratio = np.clip(rng.normal(0.15, 0.01, n_days), 0.10, 0.20)           # coal t / clinker t
    total_coal_cons = real_ratio * clinker_prod
    kiln_coal_cons = total_coal_cons * 0.7 + rng.normal(0, 5, n_days)
    calc_coal_cons = total_coal_cons * 0.3 + rng.normal(0, 3, n_days)

    return pd.DataFrame({
        "TAG": dates,
        "Clinker_Prod": clinker_prod,
        "coal_feed_rate_tph": coal_feed_rate_tph,
        "kiln_rpm": kiln_rpm,
        "ph_fan_speed": ph_fan_speed,
        "avg_tyre_temp": avg_tyre_temp,
        "US_Coal_TPH": us_coal_tph,
        "PETCOKE_TPH": petcoke_tph,
        "Kiln_Coal_Cons": kiln_coal_cons,
        "CALC_Coal_Cons": calc_coal_cons,
    })


def build_base_dataset(n_days: int = N_DAYS) -> pd.DataFrame:
    """Base rows with coal quality, two-way blend properties and both targets."""
    df = generate_base_operational(n_days, SEED_BASE)
    df = pd.merge(df, generate_coal_quality(df["TAG"], seed=SEED_QUALITY), on="TAG")

    total_feed = df["US_Coal_TPH"] + df["PETCOKE_TPH"]
    us = (df["US_Coal_TPH"] / total_feed).fillna(0.0)
    pet = (df["PETCOKE_TPH"] / total_feed).fillna(0.0)

    cols = {
        "total_feed": total_feed,
        "us_fraction": us,
        "petcoke_fraction": pet,
        "fsa_fraction": 0.0,
        "blend_gcv": df["us_gcv"] * us + df["petcoke_gcv"] * pet,
        "blend_ash": df["us_ash"] * us + df["petcoke_ash"] * pet,
        "blend_moisture": df["us_moisture"] * us + df["petcoke_moisture"] * pet,
        "blend_vm": df["us_vm"] * us + df["petcoke_vm"] * pet,
        "total_coal_cons": df["Kiln_Coal_Cons"] + df["CALC_Coal_Cons"],
    }
    cols["real_ratio"] = cols["total_coal_cons"] / df["Clinker_Prod"]
    df = pd.concat([df, pd.DataFrame(cols, index=df.index)], axis=1)

    rng = np.random.default_rng(SEED_TARGETS)
    args = (df["coal_feed_rate_tph"].values, df["kiln_rpm"].values, df["ph_fan_speed"].values,
            df["blend_ash"].values, df["blend_gcv"].values)
    df["shc"] = st.shc(*args, rng)
    df["free_lime"] = st.free_lime(*args, rng)
    return df


def assign_time_split(df: pd.DataFrame, test_size: float, n_blocks: int = N_TRAIN_BLOCKS) -> pd.DataFrame:
    """Mark the last `test_size` fraction of days as test; cut the rest into time blocks."""
    df = df.sort_values("TAG").reset_index(drop=True)
    n_test = int(round(len(df) * test_size))
    n_train = len(df) - n_test
    df["split"] = "train"
    df.loc[n_train:, "split"] = "test"
    df["block"] = -1
    df.loc[: n_train - 1, "block"] = np.arange(n_train) * n_blocks // n_train
    return df


def run_pipeline() -> None:
    config = load_config(PROJECT_ROOT / "configs" / "config.yaml")
    test_size = config.get("model", {}).get("test_size", 0.2)

    processed_dir = PROJECT_ROOT / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    base = assign_time_split(build_base_dataset(), test_size)
    base.to_csv(processed_dir / "merged_dataset.csv", index=False)
    print(f"Saved synthetic base dataset: {base.shape}")

    n_aug_test = int(round(N_AUG * test_size))
    n_aug_train = N_AUG - n_aug_test
    aug_parts = []
    for b in range(N_TRAIN_BLOCKS):
        n_b = n_aug_train // N_TRAIN_BLOCKS + (1 if b < n_aug_train % N_TRAIN_BLOCKS else 0)
        part = augment_with_fsa_blends(base[base.block == b], n_b, SEED_AUG_TRAIN + 100 * b)
        part["split"], part["block"] = "train", b
        aug_parts.append(part)
    aug_test = augment_with_fsa_blends(base[base.split == "test"], n_aug_test, SEED_AUG_TEST)
    aug_test["split"], aug_test["block"] = "test", -1

    base["_augmented"] = False
    train = pd.concat([base, *aug_parts, aug_test], ignore_index=True)
    train.to_csv(processed_dir / "training_dataset.csv", index=False)
    print(f"Saved synthetic training dataset: {train.shape} "
          f"(train={int((train.split == 'train').sum())}, test={int((train.split == 'test').sum())})")


if __name__ == "__main__":
    run_pipeline()

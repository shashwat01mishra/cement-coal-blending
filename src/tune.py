"""Tune XGBoost hyperparameters with time-series CV on the TRAIN period only.

The test period is never loaded here. Folds are expanding windows over the
train period's time blocks (the ``block`` column written by the generator):
fold k trains on blocks 0..k-1 and validates on block k. Each block's FSA rows
were generated only from that block's base rows, so a fold's training rows never
borrow values from its validation block.

For each grid point, every fold fits up to MAX_TREES trees with early stopping on
that fold's validation rows. The grid point with the lowest mean validation RMSE
wins, and its tree count is the mean best iteration across folds. Early stopping
on the validation fold makes the CV score slightly optimistic. That only affects
model selection; the test period is scored once, afterwards, by src/model.py.

Usage:  python -m src.tune            (writes configs/tuned_params.yaml)
"""

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_config
from src.features import get_feature_columns

GRID = {
    "max_depth": [2, 3, 4, 6],
    "learning_rate": [0.03, 0.1],
    "min_child_weight": [1, 5, 20],
}
MAX_TREES = 2000
EARLY_STOPPING_ROUNDS = 50
TARGETS = {"shc": "shc", "freelime": "free_lime"}


def load_train_period() -> pd.DataFrame:
    df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "training_dataset.csv")
    train = df[df["split"] == "train"].copy()
    assert (train["block"] >= 0).all(), "train rows must all have a time block"
    return train  # test rows are dropped here and never used below


def cv_folds(train: pd.DataFrame):
    blocks = sorted(train["block"].unique())
    for k in blocks[1:]:
        yield k, train[train["block"] < k], train[train["block"] == k]


def evaluate(params: dict, train: pd.DataFrame, target: str, seed: int) -> dict:
    feats = get_feature_columns()
    rmses, r2s_base, best_iters = [], [], []
    for _, tr, va in cv_folds(train):
        model = XGBRegressor(n_estimators=MAX_TREES, early_stopping_rounds=EARLY_STOPPING_ROUNDS,
                             random_state=seed, n_jobs=-1, **params)
        model.fit(tr[feats], tr[target], eval_set=[(va[feats], va[target])], verbose=False)
        pred = model.predict(va[feats])
        rmses.append(float(np.sqrt(mean_squared_error(va[target], pred))))
        base = ~va["_augmented"].astype(bool).values
        r2s_base.append(float(r2_score(va[target].values[base], pred[base])))
        best_iters.append(int(model.best_iteration) + 1)
    return {"cv_rmse": float(np.mean(rmses)), "cv_r2_base": float(np.mean(r2s_base)),
            "n_estimators": int(round(np.mean(best_iters)))}


def main() -> None:
    config = load_config(PROJECT_ROOT / "configs" / "config.yaml")
    seed = config.get("model", {}).get("random_state", 42)
    train = load_train_period()
    print(f"Tuning on {len(train)} train-period rows, {train['block'].nunique()} time blocks "
          f"({train['block'].nunique() - 1} expanding-window folds). Test period not loaded.")

    out = {"method": "expanding-window time-series CV over train-period blocks; early stopping per fold",
           "grid": GRID, "max_trees": MAX_TREES, "early_stopping_rounds": EARLY_STOPPING_ROUNDS}
    for name, target in TARGETS.items():
        results = []
        for values in itertools.product(*GRID.values()):
            params = dict(zip(GRID.keys(), values))
            results.append({**params, **evaluate(params, train, target, seed)})
        results.sort(key=lambda r: r["cv_rmse"])
        best = results[0]
        default = evaluate({"max_depth": 6, "learning_rate": 0.1, "min_child_weight": 1}, train, target, seed)
        print(f"[{name}] best: depth={best['max_depth']} lr={best['learning_rate']} "
              f"mcw={best['min_child_weight']} trees={best['n_estimators']} | "
              f"CV RMSE {best['cv_rmse']:.4f}, CV R² base {best['cv_r2_base']:.4f}")
        out[name] = {
            "params": {k: best[k] for k in ["max_depth", "learning_rate", "min_child_weight", "n_estimators"]},
            "cv_rmse": best["cv_rmse"],
            "cv_r2_base": best["cv_r2_base"],
            "default_params_cv_rmse_with_early_stopping": default["cv_rmse"],
            "top5": results[:5],
        }

    path = PROJECT_ROOT / "configs" / "tuned_params.yaml"
    path.write_text(yaml.safe_dump(out, sort_keys=False))
    print(f"Wrote {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

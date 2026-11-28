import argparse
import sys
import json
from pathlib import Path
from typing import Any, Dict, Union

import pandas as pd
import joblib
from xgboost import XGBRegressor
from sklearn.base import BaseEstimator
from sklearn.metrics import r2_score, mean_absolute_error

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_config
from src.features import build_feature_matrix
from src.synthetic_targets import noise_ceiling_r2


def load_tuned_params(target: str) -> dict[str, Any] | None:
    """Hyperparameters chosen by src/tune.py for `target` ('shc' or 'freelime'), if tuned."""
    import yaml
    path = PROJECT_ROOT / "configs" / "tuned_params.yaml"
    if not path.exists():
        return None
    return (yaml.safe_load(path.read_text()) or {}).get(target, {}).get("params")


def build_tuned_model(params: dict[str, Any], random_state: int) -> BaseEstimator:
    return XGBRegressor(random_state=random_state, n_jobs=-1, **params)


def build_model(config: dict[str, Any]) -> BaseEstimator:
    """Instantiate an XGBoost regressor from config model params.

    Args:
        config: Configuration dict with a ``model`` section.

    Returns:
        Untrained sklearn-compatible estimator.
    """
    model_params = config.get("model", {})
    # Map typical YAML config keys to XGBRegressor parameters
    # The config has: n_estimators, max_depth, learning_rate, random_state
    return XGBRegressor(
        n_estimators=model_params.get("n_estimators", 100),
        max_depth=model_params.get("max_depth", 6),
        learning_rate=model_params.get("learning_rate", 0.1),
        random_state=model_params.get("random_state", 42),
        n_jobs=-1
    )


def train_model(
    model: BaseEstimator,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> BaseEstimator:
    """Fit the model on training data.

    Args:
        model: Estimator to train.
        X_train: Training feature matrix.
        y_train: Training target values.

    Returns:
        Fitted estimator.
    """
    model.fit(X_train, y_train)
    return model


def predict(model: BaseEstimator, X: pd.DataFrame) -> pd.Series:
    """Generate predictions for the given feature matrix.

    Args:
        model: Fitted estimator.
        X: Feature matrix.

    Returns:
        Series of predicted outcomes.
    """
    preds = model.predict(X)
    return pd.Series(preds, index=X.index)


def save_model(model: BaseEstimator, path: str | Path) -> None:
    """Serialize a trained model to disk.

    Args:
        model: Fitted estimator to save.
        path: Destination file path.
    """
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, dest)


def load_model(path: str | Path) -> BaseEstimator:
    """Load a serialized model from disk.

    Args:
        path: Path to the saved model file.

    Returns:
        Loaded estimator.
    """
    return joblib.load(path)


def split_frames(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train, test) using the ``split`` column written by the generator."""
    if "split" not in df.columns:
        raise ValueError("training_dataset.csv has no 'split' column; rerun src.generate_synthetic_base")
    return df[df["split"] == "train"].copy(), df[df["split"] == "test"].copy()


def _scores(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float]:
    if len(y_true) < 2:
        return {"r2": float("nan"), "mae": float("nan"), "n": int(len(y_true))}
    return {"r2": float(r2_score(y_true, y_pred)), "mae": float(mean_absolute_error(y_true, y_pred)),
            "n": int(len(y_true))}


def run_training_cli():
    parser = argparse.ArgumentParser(description="Train XGBoost model for SHC or Free Lime.")
    parser.add_argument("--target", type=str, required=True, choices=["shc", "freelime"],
                        help="Target column to train: 'shc' or 'freelime'.")
    args = parser.parse_args()

    config = load_config(PROJECT_ROOT / "configs" / "config.yaml")

    data_path = PROJECT_ROOT / "data" / "processed" / "training_dataset.csv"
    if not data_path.exists():
        print(f"Error: {data_path} not found. Run `python -m src.generate_synthetic_base` first.")
        sys.exit(1)
    df = pd.read_csv(data_path)

    target_col = "free_lime" if args.target == "freelime" else "shc"
    df_train, df_test = split_frames(df)

    from src.features import get_feature_columns
    feature_cols = get_feature_columns()

    print(f"Training XGBoost model for target: {args.target}")
    print(f"Train rows: {len(df_train)}, test rows: {len(df_test)} (held-out time period)")

    is_base = df_test["_augmented"] == False  # noqa: E712
    y_test = df_test[target_col]

    def fit_and_score(estimator):
        fitted = train_model(estimator, df_train[feature_cols], df_train[target_col])
        tr_pred, te_pred = predict(fitted, df_train[feature_cols]), predict(fitted, df_test[feature_cols])
        return fitted, {
            "train": _scores(df_train[target_col], tr_pred),
            "test_base": _scores(y_test[is_base], te_pred[is_base]),
            "test_fsa_augmented": _scores(y_test[~is_base], te_pred[~is_base]),
            "test_overall": _scores(y_test, te_pred),
        }

    m = config.get("model", {})
    default_params = {"n_estimators": m.get("n_estimators", 100), "max_depth": m.get("max_depth", 6),
                      "learning_rate": m.get("learning_rate", 0.1), "min_child_weight": 1}
    default_model, default_scores = fit_and_score(build_model(config))
    default_scores["hyperparameters"] = default_params

    tuned_params = load_tuned_params(args.target)
    if tuned_params:
        model, scores = fit_and_score(build_tuned_model(tuned_params, m.get("random_state", 42)))
        scores["hyperparameters"] = tuned_params
        scores["hyperparameters_source"] = "configs/tuned_params.yaml (time-series CV on train period)"
        scores["before_tuning"] = default_scores
    else:
        model, scores = default_model, default_scores
        scores["hyperparameters_source"] = "configs/config.yaml defaults (untuned)"
    scores["noise_ceiling_r2_test_base"] = noise_ceiling_r2(y_test[is_base], target_col)

    print(f"\nModel performance for {args.target} ({scores['hyperparameters_source']}):")
    for k in ["train", "test_base", "test_fsa_augmented", "test_overall"]:
        line = f"  {k:20s} R^2 {scores[k]['r2']:.4f} | MAE {scores[k]['mae']:.4f} | n={scores[k]['n']}"
        if tuned_params:
            line += f"   (untuned: R^2 {default_scores[k]['r2']:.4f})"
        print(line)
    print(f"  noise ceiling (test_base) R^2 {scores['noise_ceiling_r2_test_base']:.4f}")

    model_name = "xgboost_heat.pkl" if args.target == "shc" else "xgboost_freelime.pkl"
    save_model(model, PROJECT_ROOT / "models" / model_name)
    print(f"Model saved to models/{model_name}\n")

    metrics_path = PROJECT_ROOT / "models" / "metrics.json"
    all_metrics = {}
    if metrics_path.exists():
        try:
            all_metrics = json.loads(metrics_path.read_text())
        except Exception:
            all_metrics = {}
    all_metrics["data"] = "synthetic (src/generate_synthetic_base.py)"
    all_metrics["split"] = (f"time-based hold-out: last {config.get('model', {}).get('test_size', 0.2):.0%} "
                            "of synthetic days, plus FSA rows generated only from that period")
    all_metrics["base_days"] = int((df["_augmented"] == False).sum())  # noqa: E712
    all_metrics["augmented_rows"] = int((df["_augmented"] == True).sum())  # noqa: E712
    all_metrics[args.target] = scores
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(all_metrics, indent=2) + "\n")


if __name__ == "__main__":
    run_training_cli()

"""SHAP explanations for the trained (synthetic-data) models.

Computes TreeSHAP values on the held-out test period and writes, for each target,
a bar plot (mean |SHAP|) and a beeswarm plot to reports/, plus reports/shap_summary.json.
This runs after training and does not influence model selection.

Usage:  python -m src.explain
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import get_feature_columns  # noqa: E402
from src.model import load_model, split_frames  # noqa: E402

MODELS = {"shc": ("xgboost_heat.pkl", "SHC (kcal/kg clinker)"),
          "freelime": ("xgboost_freelime.pkl", "Free lime (%)")}


def main() -> None:
    df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "training_dataset.csv")
    _, test = split_frames(df)
    X = test[get_feature_columns()]
    reports = PROJECT_ROOT / "reports"
    reports.mkdir(exist_ok=True)
    summary = {"rows": "test period (base + FSA rows)", "n": int(len(X))}

    for name, (fname, label) in MODELS.items():
        model = load_model(PROJECT_ROOT / "models" / fname)
        values = shap.TreeExplainer(model).shap_values(X)
        mean_abs = dict(sorted(zip(X.columns, np.abs(values).mean(axis=0).round(4).tolist()),
                               key=lambda kv: -kv[1]))
        summary[name] = {"mean_abs_shap": mean_abs}

        for kind in ["bar", "dot"]:
            plt.figure()
            shap.summary_plot(values, X, plot_type=kind, show=False)
            plt.title(f"{label}: SHAP on held-out synthetic test period", fontsize=10)
            plt.tight_layout()
            out = reports / f"shap_{'bar' if kind == 'bar' else 'beeswarm'}_{name}.png"
            plt.savefig(out, dpi=130)
            plt.close()
            print(f"wrote {out.relative_to(PROJECT_ROOT)}")

    (reports / "shap_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

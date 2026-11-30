"""P5-06: global SHAP importance for the shipped model, and for the leaky model next to it.

Writes docs/figures/shap_importance.png, docs/figures/shap_beeswarm.png and evals/shap.json.
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import shap

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.data import EVALS, FIGURES, MODELS, load, split  # noqa: E402
from app.explain import NAMES, contributions  # noqa: E402


def importance(bundle, X):
    values, _ = contributions(bundle["model"], X[bundle["features"]])
    return values.abs().mean().sort_values(ascending=False), values


def main():
    _, test, _, _ = split(load())
    shipped = joblib.load(MODELS / "without_pv_lightgbm.joblib")
    leaky = joblib.load(MODELS / "with_pv_lightgbm.joblib")
    imp, values = importance(shipped, test)
    imp_leaky, _ = importance(leaky, test)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, s, title in [(axes[0], imp, "Shipped model (no PageValues)"),
                         (axes[1], imp_leaky, "With PageValues (leaky, not shipped)")]:
        s = s.iloc[::-1]
        ax.barh([NAMES[f] for f in s.index], s.values,
                color=["#c0392b" if f == "PageValues" else "#2c7fb8" for f in s.index])
        ax.set_title(title)
        ax.set_xlabel("Mean |SHAP value| (log-odds)")
    fig.suptitle("What drives the purchase prediction (test set, LightGBM)")
    fig.tight_layout()
    fig.savefig(FIGURES / "shap_importance.png", dpi=150)

    X = test[shipped["features"]]
    plt.figure()
    shap.summary_plot(values.to_numpy(), X.apply(lambda c: c.cat.codes if c.dtype == "category" else c),
                      feature_names=[NAMES[f] for f in X.columns], show=False, max_display=12)
    plt.title("Shipped model: SHAP value per session (red = high feature value)")
    plt.tight_layout()
    plt.savefig(FIGURES / "shap_beeswarm.png", dpi=150)

    out = {"shipped": imp.round(4).to_dict(), "with_page_values": imp_leaky.round(4).to_dict(),
           "page_values_share_of_leaky_importance": float(imp_leaky["PageValues"] / imp_leaky.sum())}
    (EVALS / "shap.json").write_text(json.dumps(out, indent=2))
    print("shipped:", ", ".join(f"{k} {v:.3f}" for k, v in imp.head(6).items()))
    print("leaky:  ", ", ".join(f"{k} {v:.3f}" for k, v in imp_leaky.head(4).items()))
    print(f"PageValues = {out['page_values_share_of_leaky_importance']:.0%} of the leaky model's total importance")


if __name__ == "__main__":
    np.random.seed(0)
    main()

"""P5-03/04/05: baselines, logistic regression and LightGBM, each with and without PageValues.

Tuning (C, tree size, number of trees, decision threshold) uses only the validation slice of train.
Final models are refit on all of train and scored once on test.
Writes evals/results.json, evals/preds_test.csv, models/<variant>_<model>.joblib and docs/figures/.
"""
import json
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay, roc_auc_score

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.data import EVALS, FIGURES, MODELS, TARGET, features, load, split  # noqa: E402
from app.metrics import best_f1_threshold, scores  # noqa: E402
from app.model import lightgbm, logistic  # noqa: E402

VARIANTS = {"with_pv": True, "without_pv": False}


def tune_logistic(cols, fit, val):
    best = None
    for C in [0.001, 0.003, 0.01, 0.03, 0.1, 1, 10]:
        m = logistic(cols, C).fit(fit[cols], fit[TARGET])
        p = m.predict_proba(val[cols])[:, 1]
        auc = roc_auc_score(val[TARGET], p)
        if best is None or auc > best["val_auc"]:
            best = {"C": C, "val_auc": auc, "threshold": best_f1_threshold(val[TARGET], p)}
    return best


def tune_lightgbm(cols, fit, val):
    best = None
    for leaves in [7, 15, 31]:
        for min_child in [20, 50, 100]:
            m = lightgbm(leaves, min_child).fit(
                fit[cols], fit[TARGET], eval_X=val[cols], eval_y=val[TARGET], eval_metric="auc",
                callbacks=[lgb.early_stopping(100, verbose=False)])
            p = m.predict_proba(val[cols])[:, 1]
            auc = roc_auc_score(val[TARGET], p)
            if best is None or auc > best["val_auc"]:
                best = {"num_leaves": leaves, "min_child_samples": min_child, "n_estimators": m.best_iteration_,
                        "val_auc": auc, "threshold": best_f1_threshold(val[TARGET], p)}
    return best


def main():
    df = load()
    train, test, fit, val = split(df)
    y = test[TARGET].to_numpy()
    results = {"sizes": {"train": len(train), "test": len(test), "fit": len(fit), "validation": len(val),
                         "buyers_test": float(y.mean())}}
    preds = pd.DataFrame({"y": y}, index=test.index)

    # Baselines need no training
    results["baseline"] = {
        "always_no": scores(y, np.zeros(len(y)), 0.5),
        "rule_pagevalues_gt_0": scores(y, (test["PageValues"] > 0).astype(float).to_numpy(), 0.5),
    }

    MODELS.mkdir(exist_ok=True)
    for variant, with_pv in VARIANTS.items():
        cols = features(with_pv)
        results[variant] = {}

        params = tune_logistic(cols, fit, val)
        lr = logistic(cols, params["C"]).fit(train[cols], train[TARGET])

        params_gb = tune_lightgbm(cols, fit, val)
        gb = lightgbm(params_gb["num_leaves"], params_gb["min_child_samples"], params_gb["n_estimators"]).fit(
            train[cols], train[TARGET])

        for name, model, p_ in [("logistic", lr, params), ("lightgbm", gb, params_gb)]:
            p = model.predict_proba(test[cols])[:, 1]
            preds[f"{variant}_{name}"] = p
            results[variant][name] = {**scores(y, p, p_["threshold"]), "tuning": p_}
            joblib.dump({"model": model, "features": cols, "threshold": p_["threshold"], "name": name,
                         "variant": variant}, MODELS / f"{variant}_{name}.joblib")
            print(f"{variant:11} {name:9} test ROC-AUC {results[variant][name]['roc_auc']:.3f} "
                  f"PR-AUC {results[variant][name]['pr_auc']:.3f} (val {p_['val_auc']:.3f})")

    EVALS.mkdir(exist_ok=True)
    (EVALS / "results.json").write_text(json.dumps(results, indent=2))
    preds.to_csv(EVALS / "preds_test.csv")
    plots(preds)


def plots(preds):
    FIGURES.mkdir(parents=True, exist_ok=True)
    y = preds["y"]
    models = [c for c in preds.columns if c != "y"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for c in models:
        RocCurveDisplay.from_predictions(y, preds[c], name=c, ax=axes[0])
        PrecisionRecallDisplay.from_predictions(y, preds[c], name=c, ax=axes[1])
    axes[0].set_title("ROC (test)")
    axes[1].set_title("Precision-recall (test)")
    fig.tight_layout()
    fig.savefig(FIGURES / "roc_pr.png", dpi=150)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "k:", label="perfectly calibrated")
    for c in models:
        frac, mean = calibration_curve(y, preds[c], n_bins=10, strategy="quantile")
        ax.plot(mean, frac, "o-", label=c, ms=4)
    ax.set_xlabel("Predicted purchase probability")
    ax.set_ylabel("Actual share of buyers")
    ax.set_title("Calibration (test, 10 equal-size bins)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "calibration.png", dpi=150)


if __name__ == "__main__":
    main()

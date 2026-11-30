# ADR-001: LightGBM for purchase propensity

- **Date:** 2026-11-30
- **Status:** accepted
- **Context:** The product needs a purchase probability per session that ranks buyers above non-buyers (ROC-AUC target ≥ 0.85), is calibrated enough to drive a € policy, can be explained per session, and runs for free on Streamlit Community Cloud. We compared two baselines, logistic regression and LightGBM on the same split, tuned on validation only ([evals](../04-evals.md)). All numbers below are without `PageValues`, which we don't use ([ADR-002](ADR-002-pagevalues-leakage.md)).
- **Options considered:**
  - **A. Rule** (e.g. `PageValues > 0`). Pros: one line, explainable. Cons: relies on the leaky feature; without it there's no single strong signal; gives no graded probability for bands.
  - **B. Logistic regression.** Pros: simple, stable, coefficients are readable. Cons:
    - ROC-AUC 0.741, PR-AUC 0.330;
    - needs hand-made transforms (log, one-hot) and misses interactions, e.g. month × traffic type.
  - **C. LightGBM.** Pros:
    - best on test: ROC-AUC 0.772 (+0.031), PR-AUC 0.358 (+0.028), and the same gap on validation;
    - well calibrated without extra calibration;
    - exact per-session SHAP values built in (`pred_contrib`), so the app needs no `shap` package;
    - small (model file < 1 MB) and fast on CPU.

    Cons: less transparent than coefficients (mitigated by SHAP); needs OpenMP (`libgomp1` on Linux, `libomp` on macOS).
- **Decision:** C, LightGBM with 15 leaves, at least 20 samples per leaf and 151 trees at learning rate 0.03, all picked on validation. The decision threshold for precision and recall reporting is 0.24 (best F1 on validation). The app doesn't use a single threshold; it uses the policy bands ([ADR-003](ADR-003-action-policy.md)).
- **Consequences:**
  - Easier: one model gives probability, explanation and policy input.
  - Harder: pinned library versions, because the model is a pickle (`requirements.txt`).
  - ROC-AUC 0.772 is below the 0.85 target. Tried and rejected on validation: engineered ratios, and a wider grid. The gap is a data limit (whole-session totals, no page-level path), not a model limit.

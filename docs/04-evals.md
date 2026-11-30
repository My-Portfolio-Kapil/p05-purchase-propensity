# Evals

## Eval set
- **Data:** UCI Online Shoppers Purchasing Intention, 12,330 sessions, 15.5% buyers ([data card](data-card.md)).
- **Split** (`app/data.py`, seed 42):
  - Stratified 80/20 on the target: **9,864 train, 2,466 test**.
  - Train is split again 80/20 into **7,891 fit and 1,973 validation**. All tuning uses the validation set: C for logistic regression, tree size and number of trees for LightGBM (early stopping), and the decision threshold.
  - Final models are refit on all of train and scored **once** on test. Test is never used for tuning.
- **Features:** 16 session features, plus `PageValues` in the "with PageValues" variant. `Month`, `VisitorType` and the 4 unlabelled codes are categories. Engineered features (total pages, seconds per product page, product share) were tried on validation and didn't help (0.762 vs. 0.767 ROC-AUC), so they're not used.

## Approaches
| | What | Tuned on validation |
|---|---|---|
| Baseline 1 | Always "no purchase" | – |
| Baseline 2 | Rule: buy if `PageValues > 0` | – |
| Logistic regression | log1p + standardised numbers, one-hot categories | C ∈ {0.001 … 10} |
| LightGBM | Gradient-boosted trees, native categories | leaves ∈ {7, 15, 31}, min samples ∈ {20, 50, 100}, trees by early stopping |

Each model is trained twice: **with** and **without** `PageValues` (leakage check, P5-05).

## Metrics and pass bar
| Metric | Definition | Pass bar |
|---|---|---|
| ROC-AUC | Chance that a random buyer is scored above a random non-buyer | ≥ 0.85 |
| PR-AUC | Average precision over all thresholds; the baseline is the buyer share (0.155) | reported |
| Precision / recall | At the threshold with the best F1 on validation | reported |
| Calibration | Predicted probability vs. actual buyer share, in 10 equal-size bins | close to the diagonal (the € simulation relies on it) |
| € impact | Policy vs. "discount everyone" and "discount nobody" (P5-07) | clear, with sensitivity |

### Why accuracy is misleading here
Only 15.5% of sessions buy. **Always saying "no purchase" is 84.5% accurate** while finding no buyer at all. The honest LightGBM is *less* accurate (76.9%) at its threshold, yet it finds 52% of buyers, and that's what targeting needs. Accuracy rewards ignoring the minority class. ROC-AUC and PR-AUC measure how well buyers are ranked above non-buyers, which is what probability bands use.

## Results (2026-11-30, test set: 2,466 sessions, 382 buyers)
| Features | Model | ROC-AUC | PR-AUC | Accuracy | Threshold | Precision | Recall |
|---|---|---|---|---|---|---|---|
| – | Always "no purchase" | 0.500 | 0.155 | 84.5% | – | – | 0% |
| PageValues only | Rule `PageValues > 0` | 0.833 | 0.467 | 86.9% | – | 55.5% | 78.0% |
| With PageValues | Logistic regression | 0.908 | 0.658 | 87.7% | 0.22 | 58.4% | 72.0% |
| With PageValues | LightGBM | **0.930** | **0.748** | 89.3% | 0.37 | 64.8% | 67.0% |
| **Without PageValues** | Logistic regression | 0.741 | 0.330 | 69.1% | 0.19 | 28.2% | 64.4% |
| **Without PageValues** | **LightGBM (shipped)** | **0.772** | **0.358** | 76.9% | 0.24 | 34.0% | 52.1% |

- Validation ROC-AUC was within 0.01 of test for every model (e.g. 0.767 vs. 0.772 for the shipped one), so there is no sign of overfitting the tuning.
- **Calibration:** all four models are close to the diagonal ([calibration.png](figures/calibration.png)). The shipped model's highest bin predicts 43% and 43% bought. Its probabilities can be used as probabilities, which the € simulation needs.
- Curves: [roc_pr.png](figures/roc_pr.png).

### Against the targets
| Target | Result |
|---|---|
| ROC-AUC ≥ 0.85 | ❌ **Missed: 0.772** for the shipped (honest) model. The leaky model reaches 0.930, but that number isn't achievable during a session (below) |
| Explanation per prediction | ✅ Top 3 SHAP reasons in plain words for every session |
| € impact vs. "discount everyone" | ✅ +€357 per 1,000 sessions under the default assumptions, with sensitivity |
| €0 | ✅ |

### The 0.85 target was missed, and stays at 0.85
**Decision (2026-11-30): ship the honest model at 0.772 ROC-AUC.**
- **Why it was missed:** the target was set in the problem statement (P5-01) *before* the leakage check. At that point we didn't know that the strongest feature, `PageValues`, partly records the purchase itself. Without it, no model or feature tried on validation got close to 0.85.
- **Upper bound:** 0.930 with `PageValues`. That shows what the data can score, not what a product predicting *during* a session can deliver.
- **The target is not lowered after the fact.** Moving it to fit the result would hide the miss. It stays at 0.85, and the result is reported as a miss.
- **v2 fix:** page values computed only from *past* sessions (e.g. the previous month's Google Analytics page values), averaged over the pages a session has seen *so far*. That keeps most of the signal without leaking the current session's purchase. It needs page-level click paths, which this dataset doesn't have.

## Leakage check (P5-05)
**Finding: `PageValues` mostly measures the purchase itself, so the honest model is 0.16 ROC-AUC worse, and misses the target.**

- **By definition:** Google Analytics gives a page a value when sessions buy *after* visiting it. A buying session's own revenue is credited to every page it visited, including the cart and checkout pages it passed through on the way to paying. So a buyer's `PageValues` is high partly *because* it bought.
- **In the data:**
  - Buy rate is 3.9% at `PageValues = 0` and 56% when it's > 0, rising to 80% above 40.
  - That one-line rule (0.833 ROC-AUC) beats all 16 other features together in the best model (0.772).
  - In the leaky LightGBM, `PageValues` accounts for 45% of total SHAP importance, twice the next feature ([shap_importance.png](figures/shap_importance.png)).
- **For the product:** the action has to happen *before* checkout. A session whose `PageValues` is high has usually already reached the pages that precede payment, so the decision is mostly made. A discount shown then is margin given to a buyer.

**Decision: ship LightGBM without `PageValues`** ([ADR-002](decisions/ADR-002-pagevalues-leakage.md)). The 0.930 model is kept only as an upper bound. The v2 fix is page values from past sessions only, for the pages seen so far ([above](#the-085-target-was-missed-and-stays-at-085)).

## Explanations (P5-06)
- SHAP values come from LightGBM's own TreeSHAP (`pred_contrib=True`). They match the `shap` package exactly and add up to the predicted probability (tested).
- **What drives the shipped model** (mean |SHAP|, log-odds):
  - exit rate of the pages visited, 0.64;
  - month, 0.32 (November high, February low);
  - time on product pages, 0.31;
  - traffic type, 0.18;
  - time on account pages, 0.11.

  See [shap_importance.png](figures/shap_importance.png) and [shap_beeswarm.png](figures/shap_beeswarm.png).
- **Per session:** the 3 features with the largest |SHAP value|, in words, e.g. "Visit in Nov: raises the chance", "29 min on product pages: raises the chance" (`app/explain.py`).
- Caveat: 4 of the features are unlabelled codes, so a reason like "Traffic type 3: lowers the chance" is true but not actionable.

## Action policy and € simulation (P5-07)
**Policy:** for each session, pick the action with the highest expected € given the calibrated probability p and the assumptions in [`config/assumptions.toml`](../config/assumptions.toml) ([ADR-003](decisions/ADR-003-action-policy.md)). That gives probability bands.

**Illustrative assumptions (not measured):**
- average order €80, gross margin 40%, discount 10%;
- a nudge costs €0.10 per session shown;
- an offer adds a peak uplift at p = 0.5 of 2 pp for a nudge and 10 pp for a discount, shrinking as 4·p·(1−p) towards p = 0 and 1.

**Bands under these assumptions:** discount for p < 0.07 · nudge for 0.07–0.96 · nothing above 0.96. No test session scores above 0.69, so in practice the choice is discount for low-intent sessions and nudge for the rest. **No likely buyer gets a discount.**

**On the 2,466 test sessions:**
| Policy | Profit | vs. discount nobody | per 1,000 sessions | Orders | Discounts given to buyers who'd buy anyway |
|---|---|---|---|---|---|
| Discount nobody | €12,224 | – | – | 382 | 0 |
| Discount everyone | €11,898 | **−€326** | −€132 | 496 | 382 |
| **Model policy** | **€12,778** | **+€554** | **+€225** | 412 | 22 |

- "Discount everyone" wins the most orders (+114) but loses money: 382 people who'd have bought anyway get €8 off each (€3,056), more than the extra orders earn.
- The policy gives only 22 discounts to sessions that bought anyway, and earns +€357 per 1,000 sessions more than "discount everyone".

**Sensitivity** (one assumption changed at a time; € vs. discount nobody per 1,000 sessions):
| Assumption | Values → policy | Values → discount everyone |
|---|---|---|
| Discount uplift 6 / 8 / **10** / 12 / 15 pp | +208 / +208 / **+225** / +249 / +470 | −575 / −354 / **−132** / +89 / +421 |
| Nudge uplift 0 / 1 / **2** / 4 pp | +16 / +89 / **+225** / +501 | −132 throughout |
| Margin 25 / 30 / **40** / 50% | +103 / +137 / **+225** / +375 | −686 / −501 / **−132** / +237 |
| Order value €40 / **80** / 120 | +78 / **+225** / +378 | −66 / **−132** / −198 |
| Nudge cost €0 / **0.10** / 0.25 / 0.50 | +295 / **+225** / +138 / +33 | −132 throughout |

See [policy_sensitivity.png](figures/policy_sensitivity.png).

**Findings**
1. **Discounting everyone only pays when discounts are very effective or margins are high** (uplift ≥ 12 pp, or margin 50%). Under the defaults it costs €132 per 1,000 sessions.
2. **A discount only ever beats doing nothing when 4 × uplift × (margin − discount) > discount**, here an uplift above 8.3 pp. Below that, the policy uses no discounts at all.
3. **Most of the policy's value comes from nudges, not discounts.** With no nudge effect, the policy earns only +€16 per 1,000. The nudge uplift is the assumption to measure first.
4. **The policy beats both baselines in every scenario, but that's partly by construction:** it is derived from the same assumptions it is scored under. The honest message is the *size* of the gap and *which assumptions move it*, not the exact €. Real uplift needs an A/B test with a random holdout.

## Results log
| Date | Model / version | Score | Notes |
|---|---|---|---|
| 2026-11-30 | Baselines, logistic regression, LightGBM, with and without PageValues | Best: LightGBM 0.930 with, 0.772 without | PageValues leaks the outcome; shipped without it ([ADR-001](decisions/ADR-001-model-choice.md), [ADR-002](decisions/ADR-002-pagevalues-leakage.md)). 0.85 target missed by the honest model; decision 2026-11-30: ship it at 0.772, target unchanged |
| 2026-11-30 | Action policy on the shipped model, default assumptions | +€554 vs. discount nobody, +€880 vs. discount everyone on 2,466 test sessions | Illustrative assumptions; nudge uplift is the biggest lever ([ADR-003](decisions/ADR-003-action-policy.md)) |

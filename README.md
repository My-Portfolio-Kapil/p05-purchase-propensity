# Purchase Propensity

> For growth PMs at e-commerce shops: predict whether a session will end in a purchase, explain why, and recommend doing nothing, showing a nudge or offering a discount, with the € impact of that policy vs. "discount everyone".

**Live demo:** [p05-purchase-propensity.streamlit.app](https://p05-purchase-propensity.streamlit.app) · **PM:** Kapil Babel · **Sprint 5** · **Cost:** €0

## Screenshots
**Score a session:** purchase probability, top 3 reasons in plain words and the recommended action.
![Score a session](docs/demo1.png)

**Model comparison:** baselines, leaky and honest models side by side, with calibration and SHAP importance.
![Model comparison](docs/demo2.png)

**€ simulation:** editable assumptions, policy bands and the € impact vs. discounting everyone or nobody.
![€ simulation](docs/demo3.png)

## The problem
Discounts and nudges are usually shown to everyone. That wastes margin on people who would have bought anyway, and treats undecided visitors (the ones an offer could tip) like everyone else. Nobody can say what "discount everyone" actually costs compared with a targeted policy. ([problem statement](docs/01-problem.md))

## What it does
1. Takes a browsing session: pages and time by page type, exit and bounce rates, month, visitor type.
2. Predicts the **purchase probability** with LightGBM.
3. Explains it: the **top 3 reasons** in plain words, from SHAP values (e.g. "29 min on product pages: raises the chance").
4. Recommends an **action**: nothing / nudge / 10% discount, from the expected € of each.
5. Shows the **€ impact** of that policy on the test set against "discount everyone" and "discount nobody", with sliders for every assumption.

## Results
Test set: 2,466 sessions, 15.5% buyers, scored once. All tuning was done on a validation slice of train.

| Metric | Target | Result |
|---|---|---|
| ROC-AUC | ≥ 0.85 | ❌ **Missed: 0.772** (shipped, honest model). Leaky upper bound: 0.930 |
| Explanation per prediction | Top reasons per session | ✅ Top 3 SHAP reasons in plain words |
| € impact vs. "discount everyone" | Clear, with sensitivity | ✅ +€357 per 1,000 sessions under illustrative assumptions |
| Cost | €0 | ✅ |

| Features | Model | ROC-AUC | PR-AUC | Precision / recall |
|---|---|---|---|---|
| – | Always "no purchase" | 0.500 | 0.155 | – / 0% |
| PageValues only | Rule `PageValues > 0` | 0.833 | 0.467 | 55% / 78% |
| With PageValues (leaky) | LightGBM | 0.930 | 0.748 | 65% / 67% |
| Without PageValues | Logistic regression | 0.741 | 0.330 | 28% / 64% |
| **Without PageValues** | **LightGBM (shipped)** | **0.772** | **0.358** | 34% / 52% |

**Accuracy is the wrong metric here.** Always saying "no purchase" is 84.5% accurate and finds no buyers. The shipped model is less accurate (76.9%) but finds half of them. Its probabilities are well calibrated ([calibration.png](docs/figures/calibration.png)), which the € policy relies on. Details: [docs/04-evals.md](docs/04-evals.md).

## The 0.85 target was missed, on purpose
- **We shipped the honest model at 0.772 ROC-AUC.** The 0.85 target was set in the problem statement *before* the leakage check. Back then we didn't know that the strongest feature, `PageValues`, partly records the purchase itself.
- **Why `PageValues` leaks:** Google Analytics gives a page value when people buy after viewing it. A buying session credits its own revenue to every page it visited, including cart and checkout. The evidence:
  - Buy rate is 3.9% at `PageValues = 0` and 56% above it.
  - That one-line rule (0.833) beats the best model using all 16 other features together.
  - It makes up 45% of the leaky model's SHAP importance.
- **The 0.930 leaky model is an upper bound, not a result.** The sessions it is surest about are already at checkout, where an offer only gives margin away.
- **The target stays at 0.85.** Lowering it after seeing the result would hide the miss.
- **v2 fix:** page values computed only from *past* sessions (e.g. last month's), averaged over the pages a session has seen *so far*. This dataset has only whole-session totals, so it can't be built here.

([ADR-002](docs/decisions/ADR-002-pagevalues-leakage.md))

## € simulation: target offers, don't discount everyone
**Illustrative assumptions, not measured**, all in [`config/assumptions.toml`](config/assumptions.toml):
- €80 average order, 40% margin, 10% discount;
- €0.10 cost per nudge shown;
- an offer adds 2 pp (nudge) or 10 pp (discount) to an undecided visitor's purchase chance, less towards p = 0 and 1.

The policy picks the action with the highest expected € per session. Under these assumptions that means **discount for p < 0.07, nudge from 0.07 to 0.96, nothing above**.

| Policy (2,466 test sessions) | Profit | vs. discount nobody | per 1,000 sessions |
|---|---|---|---|
| Discount nobody | €12,224 | – | – |
| Discount everyone | €11,898 | −€326 | −€132 |
| **Model policy** | **€12,778** | **+€554** | **+€225** |

- **Discounting everyone wins 114 extra orders but loses money.** 382 people who would have bought anyway get €8 off each.
- **A discount only pays above 8.3 pp uplift** with these margins; below that the policy uses none.
- **Most of the value comes from nudges.** With no nudge effect the policy earns only +€16 per 1,000 sessions, so the nudge uplift is the first thing to A/B test.
- **The policy beats both baselines in every scenario, but partly by construction:** it is optimised under the same assumptions it is scored with. Read it as the size of the opportunity and which assumptions matter, not a forecast.

![€ impact under different assumptions](docs/figures/policy_sensitivity.png)

## How it works
```mermaid
flowchart LR
  S[Session features<br/>no PageValues] --> M[LightGBM<br/>purchase probability]
  M --> X[TreeSHAP<br/>top 3 reasons]
  M --> P[Expected € per action<br/>config/assumptions.toml]
  P --> A[nothing / nudge / discount]
  M --> E[€ simulation<br/>vs. discount everyone / nobody]
```

- **Data and split** ([`app/data.py`](app/data.py)): stratified 80/20 train/test (seed 42), with a validation slice of train for tuning.
- **Models** ([`scripts/train.py`](scripts/train.py)):
  - two baselines, logistic regression and LightGBM, each trained with and without `PageValues`;
  - LightGBM was chosen for the best ranking, good calibration and built-in SHAP ([ADR-001](docs/decisions/ADR-001-model-choice.md)).
- **Explanations** ([`app/explain.py`](app/explain.py)):
  - LightGBM's exact TreeSHAP values (`pred_contrib`), so the app needs no `shap` package;
  - the 3 largest are turned into sentences;
  - globally, exit rate, month and time on product pages matter most ([shap_importance.png](docs/figures/shap_importance.png)).
- **Policy** ([`app/policy.py`](app/policy.py)): expected € of each action given p, simulated on the test set with one-at-a-time sensitivity ([ADR-003](docs/decisions/ADR-003-action-policy.md)).
- **App** ([`app/app.py`](app/app.py)): Streamlit, with tabs for scoring a session, the model comparison and the € simulation. No torch, so it fits Streamlit Community Cloud.

## Key product decisions
- [ADR-001: LightGBM for purchase propensity](docs/decisions/ADR-001-model-choice.md)
- [ADR-002: Drop PageValues: it leaks the purchase](docs/decisions/ADR-002-pagevalues-leakage.md)
- [ADR-003: Action by expected €, as probability bands, with assumptions in one config file](docs/decisions/ADR-003-action-policy.md)

## Limitations & what's next
- **Missed ranking target** (0.772 vs. 0.85). Next: page values from past sessions only (see above).
- **Whole-session totals.** Even without `PageValues`, the model sees the full session. At minute 2 of a live session, less is known, so live performance will be lower. A real version needs page-level click paths and scoring at fixed points in the session.
- **Uplift is assumed, not measured.** The € results compare policies under stated assumptions. The next step is an A/B test with a random holdout per band, then an uplift model.
- **One unnamed shop, one year (around 2017), no January or April.** The month effect is partly an artefact of sampling.
- **Unlabelled codes.** Operating system, browser, region and traffic type are integers, so a reason like "Traffic type 3" is true but not actionable.
- **Only 0% or 10% discount**, no personalised amounts.

## Built with
Python · LightGBM · scikit-learn · SHAP · pandas · Streamlit · matplotlib

**Data:** [Online Shoppers Purchasing Intention Dataset](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) by C. Sakar and Y. Kastro, UCI Machine Learning Repository (2018), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Paper: Sakar et al. (2019), Neural Computing and Applications, [10.1007/s00521-018-3523-0](https://doi.org/10.1007/s00521-018-3523-0). Details and known gaps: [data card](docs/data-card.md).

## Run locally
Needs Python 3.12. On macOS, LightGBM needs OpenMP: `brew install libomp`. No API keys.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
streamlit run app/app.py            # http://localhost:8501
```

- Tests: `pytest -q`
- Reproduce everything:
  ```bash
  python scripts/download.py   # UCI dataset -> data/ (not committed)
  python scripts/train.py      # baselines and models, with and without PageValues
  python scripts/explain.py    # SHAP charts
  python scripts/simulate.py   # € simulation and sensitivity
  ```
- **Streamlit Community Cloud:** main file `app/app.py`, Python 3.12, no secrets. `requirements.txt` and `packages.txt` (`libgomp1`) are picked up automatically.

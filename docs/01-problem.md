# Problem statement: Purchase Propensity

**PM:** Kapil · **Sprint:** 5

## User
A growth PM at an e-commerce shop who decides which visitors see a nudge (e.g. "only 2 left", free-shipping reminder) or a discount.

## Pain
- Discounts and nudges are shown to everyone, or by crude rules ("returning visitor", "cart value > €50").
- Margin is wasted on people who would have bought anyway: a 10% discount to a sure buyer is 10% of the order given away.
- Undecided visitors, the ones an offer could actually tip, get the same treatment as people who were never going to buy, so the offer budget isn't aimed where it changes behaviour.
- Nobody can say what the current "discount everyone" policy costs compared with a targeted one.

## Why AI
A rule looks at one or two signals. A model can weigh the whole session (pages viewed, time on product pages, bounce and exit rates, month, visitor type) into one purchase probability, and explain which signals drove it. That probability is what a targeting policy needs: do nothing for likely buyers, nudge the undecided, discount only where it's worth the margin.

## What v1 does
1. Takes the features of a browsing session.
2. Predicts the probability that the session ends in a purchase.
3. Explains the prediction: the top 3 reasons in plain words.
4. Recommends an action: **nothing / nudge / 10% discount**, from probability bands.
5. Shows the € impact of that policy against "discount everyone" and "discount nobody", under clearly labelled assumptions.

## Success metrics
| Metric | Target | How measured |
|---|---|---|
| Ranking quality | ROC-AUC ≥ 0.85 | Held-out test set, never used for tuning (P5-04) |
| Honest model | Works with information available *during* the session | Leakage check (P5-05) |
| Explanations | Every prediction comes with its top 3 reasons | SHAP (P5-06) |
| € impact | A clear € difference of the action policy vs. "discount everyone", and how it moves when the assumptions move | Simulation on the test set (P5-07) |
| Cost | €0 | Open-source models, free hosting |

## Out of scope (v1)
- Real-time integration with a shop or tag manager
- Measuring real uplift: the uplift from nudges and discounts is an assumption here, not measured. That needs an A/B test or an uplift model trained on randomised offers
- Personalised discount sizes (only 0% or 10%)
- Users across sessions (the dataset has one row per session, no user id)

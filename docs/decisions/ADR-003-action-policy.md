# ADR-003: Action by expected €, as probability bands, with assumptions in one config file

- **Date:** 2026-11-30
- **Status:** accepted
- **Context:** Today discounts and nudges go to everyone. The model gives a calibrated purchase probability p per session ([ADR-001](ADR-001-model-choice.md)). We need a rule that turns p into **nothing / nudge / 10% discount**, and a way to show its € impact. The dataset has no order values and no offer experiments, so the effect of an offer can only be assumed.
- **Options considered:**
  - **A. Hand-picked bands** (e.g. discount 0.2–0.5, nudge 0.5–0.8). Pros: easy to explain. Cons: arbitrary; no reason the edges fit a given shop's margin.
  - **B. Expected-value policy.** For each p, compute the expected € of each action and pick the highest. It becomes bands because the values are smooth in p. Pros:
    - the bands follow from the economics and move when the assumptions change;
    - every assumption is explicit, in [`config/assumptions.toml`](../../config/assumptions.toml).

    Cons: relies on calibrated probabilities (checked: they are) and on assumed uplift.
  - **C. Uplift model** (predict the *change* in purchase probability per action). Pros: the right tool. Cons: needs randomised offer data, which we don't have.
- **Decision:** B.
  - **The model of an offer:**
    - it raises an undecided visitor's purchase probability most, by a peak uplift at p = 0.5, shrinking as 4·p·(1−p) towards p = 0 and p = 1;
    - a discount costs only when redeemed, i.e. discount × order value on every buyer, including those who'd have bought anyway;
    - a nudge costs a fixed € per session shown.
  - **Simulated** on the test set against "discount everyone" and "discount nobody", with one-at-a-time sensitivity. The app lets you change every assumption.
- **Consequences:**
  - Default assumptions (all illustrative): €80 order, 40% margin, 10% discount, nudge €0.10, uplift 2 pp nudge / 10 pp discount.
    - Bands: discount for p < 0.07, nudge for 0.07–0.96, nothing above.
    - On the test set: **+€225 per 1,000 sessions vs. discount nobody, +€357 vs. discount everyone**. Discount everyone loses €132.
  - The policy never gives a likely buyer a discount. A discount only ever pays if 4 × uplift × (margin − discount) > discount, here 8.3 pp.
  - Most value comes from nudges, so the nudge uplift is the first thing to measure.
  - **The policy beats both baselines partly by construction**, because it is optimised under the same assumptions it is scored with. The comparison shows the size of the opportunity and which assumptions matter, not a forecast.
  - Before real use: an A/B test with a random holdout per band to measure the uplifts, then replace the assumptions, or move to option C.

# ADR-002: Drop PageValues: it leaks the purchase

- **Date:** 2026-11-30
- **Status:** accepted
- **Context:** The product predicts *during* a session, so a nudge or discount can still change the outcome. `PageValues` is Google Analytics' average value of the pages a session visited, where a page earns value from purchases that happen after it is viewed. A buying session credits its own revenue to every page it visited, including cart and checkout. With `PageValues`, LightGBM reaches ROC-AUC 0.930; without it, 0.772 ([evals](../04-evals.md)).
- **Evidence of leakage:**
  - Buy rate is 3.9% at `PageValues = 0` and 56% above 0, rising to 80% above 40.
  - The rule `PageValues > 0` alone (0.833) beats the best model using all 16 other features (0.772).
  - `PageValues` is 45% of the leaky model's total SHAP importance, twice the next feature.
  - The data has whole-session totals only, so we can't tell which page values were known before the decision point.
- **Options considered:**
  - **A. Keep `PageValues`.** Pros: 0.930 ROC-AUC, meets the 0.85 target. Cons: much of that score comes from the purchase being under way. In production, the sessions it is most sure about are the ones already at checkout, where an offer only gives margin away. The reported score would be a promise the product can't keep.
  - **B. Drop `PageValues`.** Pros: uses only signals available mid-session (pages, time, exit and bounce rates, month, visitor type). Cons: 0.772 ROC-AUC, below target.
  - **C. Replace it with a leak-free version:** page values from *earlier* periods, for the pages seen *so far*. Pros: probably recovers part of the signal honestly. Cons: needs page-level click paths, which this dataset doesn't have.
- **Decision:** B for v1, with A reported as an upper bound and C as the next step for a real shop.
- **Consequences:**
  - The success metric is missed (0.772 vs. 0.85), and we report that rather than a number we don't trust.
  - Exit rate, month and time on product pages become the main signals.
  - Lesson for future projects: check every feature for "would I know this at prediction time?" before modelling. A single feature that beats the whole model is a red flag.
  - Even without `PageValues`, the model sees whole-session totals. At minute 2 of a real session, fewer pages and less time are known, so live performance will be lower still.

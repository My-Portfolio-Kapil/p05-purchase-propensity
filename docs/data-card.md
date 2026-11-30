# Data card: Online Shoppers Purchasing Intention

## Source
- **Dataset:** [Online Shoppers Purchasing Intention Dataset](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset), UCI Machine Learning Repository, id 468. Creators: C. Sakar and Yomi Kastro, 2018. DOI [10.24432/C5F88Q](https://doi.org/10.24432/C5F88Q).
- **Paper:** Sakar, Polat, Katircioglu, Kastro (2019), *Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks*, Neural Computing and Applications, [10.1007/s00521-018-3523-0](https://doi.org/10.1007/s00521-018-3523-0).
- **Origin:** sessions on one (unnamed) online shop over one year. Each session belongs to a different user, so no user appears twice.
- **Downloaded:** 2026-11-30 with the `ucimlrepo` package into `data/online_shoppers_intention.csv`. Not committed (`data/` is in `.gitignore`). Re-download with:
  ```bash
  python scripts/download.py
  ```

## Licence
**CC BY 4.0** (Creative Commons Attribution 4.0 International), as stated on the UCI page. Use and redistribution are allowed with credit; we credit the source and the creators here and in the README.

## Size
- **12,330 sessions**, 17 features and 1 target. No missing values.
- **1,908 buyers (15.5%)**: `Revenue = True` means the session ended in a purchase. 10,422 sessions (84.5%) didn't.

## Columns
| Column | What it is | Values |
|---|---|---|
| `Administrative`, `Informational`, `ProductRelated` | Number of pages of each type visited in the session | 0–27, 0–24, 0–705 |
| `…_Duration` | Seconds spent on each page type | median 7.5 s, 0 s, 599 s |
| `BounceRates` | Google Analytics bounce rate of the pages visited (average) | 0–0.2 |
| `ExitRates` | Google Analytics exit rate of the pages visited (average) | 0–0.2 |
| `PageValues` | Google Analytics page value of the pages visited (average), i.e. how much the pages tend to precede revenue | 0–362, median 0 |
| `SpecialDay` | Closeness to a special day such as Mother's Day or Valentine's Day | 0–1 (non-zero in 10% of sessions) |
| `Month` | Month of the session | 10 months, no Jan or Apr |
| `OperatingSystems`, `Browser`, `Region`, `TrafficType` | Integer codes, not explained by the creators | 8, 13, 9, 20 codes |
| `VisitorType` | Returning_Visitor, New_Visitor, Other | 86%, 14%, 1% |
| `Weekend` | Session on a weekend | 23% |
| `Revenue` | **Target:** the session ended in a purchase | 15.5% True |

## What predicts a purchase (first look)
| Signal | Buy rate |
|---|---|
| `PageValues > 0` (22% of sessions) | **56.3%** |
| `PageValues = 0` | 3.9% |
| New visitors / returning visitors | 24.9% / 13.9% |
| November / February | 25.4% / 1.6% |
| Weekend / weekday | 17.4% / 14.9% |

81% of buyers (1,538 of 1,908) have `PageValues > 0`; 11% of non-buyers do.

## Known gaps and risks
- **`PageValues` may leak the outcome.** Google Analytics gives a page value to pages that are visited *before a transaction*, and the value of a session's own purchase counts towards it. The checkout pages a buyer passes through are, by definition, high-value pages. So a high `PageValues` may partly record that the purchase is already happening, which a model used *during* the session couldn't know yet. Checked in P5-05.
- **Session-level aggregates, not a click stream.** We see totals for the whole session, not the state at minute 2. A real "predict during the session" product would only have the pages seen so far. The model is trained on full sessions, so it's optimistic about early-session predictions.
- **Unexplained codes.** `OperatingSystems`, `Browser`, `Region` and `TrafficType` are integers with no labels, so explanations can only say "traffic type 2", not "Google Ads".
- **Missing months.** No January or April sessions; March and May cover 43% of the data, November and December 38%. Seasonal effects are partly an artefact of sampling.
- **One shop, one year, around 2017.** Unknown shop, country and product range; buy rates won't transfer directly to another shop.
- **No revenue amount.** `Revenue` is only true/false, so the € simulation (P5-07) needs an assumed average order value.
- **125 exact duplicate rows** (201 rows involved). Nearly all are one-page sessions with bounce and exit rate 0.2 and no purchase. They're plausible identical sessions, so they are kept. A few may land in both train and test, which matters little for such trivial sessions.
- **Imbalance:** 15.5% buyers. Always predicting "no purchase" is 84.5% accurate, so accuracy is the wrong metric (see [evals](04-evals.md)).

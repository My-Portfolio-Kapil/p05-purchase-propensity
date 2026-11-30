"""Purchase Propensity: session -> purchase probability, top 3 reasons and the recommended action.

Run: streamlit run app/app.py
"""
import dataclasses
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.data import CODES, EVALS, FIGURES, MODELS, MONTHS, VISITOR_TYPES, prepare  # noqa: E402
from app.explain import reasons, sentence  # noqa: E402
from app.policy import ACTIONS, Assumptions, bands, choose, compare, expected_value  # noqa: E402
from app.presets import PRESETS  # noqa: E402

SHIPPED = "without_pv_lightgbm"
ACTION_TEXT = {"nothing": "Do nothing", "nudge": "Show a nudge", "discount": "Offer 10% discount"}
ACTION_COLOR = {"nothing": "gray", "nudge": "blue", "discount": "orange"}
NAMES = {"always_no": "Always \"no purchase\"", "rule_pagevalues_gt_0": "Rule: PageValues > 0",
         "logistic": "Logistic regression", "lightgbm": "LightGBM"}


@st.cache_resource
def load_model():
    return joblib.load(MODELS / f"{SHIPPED}.joblib")


@st.cache_data
def load_evals():
    return (json.loads((EVALS / "results.json").read_text()), pd.read_csv(EVALS / "preds_test.csv", index_col=0))


def session_inputs():
    preset = st.segmented_control("Start from a real test session", list(PRESETS), default="Undecided")
    s = dict(PRESETS[preset or "Undecided"])
    key = preset or "Undecided"
    c1, c2, c3 = st.columns(3)
    with c1:
        s["ProductRelated"] = st.number_input("Product pages viewed", 0, 705, s["ProductRelated"], key=f"pr{key}")
        s["ProductRelated_Duration"] = 60 * st.number_input(
            "Minutes on product pages", 0.0, 1000.0, round(s["ProductRelated_Duration"] / 60, 1), key=f"prd{key}")
        s["Administrative"] = st.number_input("Account pages viewed", 0, 27, s["Administrative"], key=f"a{key}")
        s["Administrative_Duration"] = 60 * st.number_input(
            "Minutes on account pages", 0.0, 60.0, round(s["Administrative_Duration"] / 60, 1), key=f"ad{key}")
    with c2:
        s["ExitRates"] = st.slider("Exit rate of pages visited", 0.0, 0.2, s["ExitRates"], 0.001, format="%.3f",
                                   key=f"e{key}", help="Google Analytics: share of views of these pages that were "
                                   "the last in a session. Lower = more engaging pages.")
        s["BounceRates"] = st.slider("Bounce rate of pages visited", 0.0, 0.2, s["BounceRates"], 0.001,
                                     format="%.3f", key=f"b{key}")
        s["Month"] = st.selectbox("Month", MONTHS, MONTHS.index(s["Month"]), key=f"m{key}",
                                  help="The data has no January or April sessions.")
        s["VisitorType"] = st.selectbox("Visitor type", VISITOR_TYPES, VISITOR_TYPES.index(s["VisitorType"]),
                                        key=f"v{key}")
    with c3:
        s["Informational"] = st.number_input("Info pages viewed", 0, 24, s["Informational"], key=f"i{key}")
        s["Informational_Duration"] = 60 * st.number_input(
            "Minutes on info pages", 0.0, 45.0, round(s["Informational_Duration"] / 60, 1), key=f"id{key}")
        s["Weekend"] = int(st.toggle("Weekend", bool(s["Weekend"]), key=f"w{key}"))
        s["SpecialDay"] = st.slider("Closeness to a special day", 0.0, 1.0, s["SpecialDay"], 0.2, key=f"sd{key}")
    with st.expander("Technical codes (unlabelled in the dataset)"):
        cols = st.columns(4)
        for col, name in zip(cols, CODES):
            options = list(CODES[name])
            s[name] = col.selectbox(name, options, options.index(s[name]), key=f"{name}{key}")
    return pd.DataFrame([s])


def score_tab(a):
    bundle = load_model()
    session = prepare(session_inputs())[bundle["features"]]
    p = float(bundle["model"].predict_proba(session)[0, 1])
    action = ACTIONS[int(choose([p], a)[0])]

    st.divider()
    left, right = st.columns([1, 2])
    with left:
        st.metric("Purchase probability", f"{p:.0%}", help="Calibrated: of sessions scored around this value, "
                  "about this share bought (test set).")
        st.badge(ACTION_TEXT[action], color=ACTION_COLOR[action])
        ev = {act: float(expected_value([p], act, a)[0]) for act in ACTIONS}
        st.caption("Expected € vs. doing nothing: " + " · ".join(f"{ACTION_TEXT[k]} €{v:+.2f}" for k, v in ev.items()))
    with right:
        st.markdown("**Top 3 reasons**")
        for r in reasons(bundle["model"], session):
            icon = ":material/arrow_upward:" if r["raises"] else ":material/arrow_downward:"
            st.markdown(f"{icon} {sentence(r)}")
        st.caption("From SHAP values: how much each signal moved this session's prediction away from the average.")


def models_tab():
    results, _ = load_evals()
    rows = []
    for group, label in [("baseline", "Baseline"), ("with_pv", "With PageValues (leaky)"),
                         ("without_pv", "Without PageValues (honest)")]:
        for name, s in results[group].items():
            rows.append({"Features": label, "Model": NAMES[name], "ROC-AUC": s["roc_auc"], "PR-AUC": s["pr_auc"],
                         "Accuracy": s["accuracy"], "Threshold": s["threshold"], "Precision": s["precision"],
                         "Recall": s["recall"]})
    st.dataframe(pd.DataFrame(rows).style.format(precision=3), hide_index=True)
    st.markdown(
        f"Test set: {results['sizes']['test']:,} sessions, {results['sizes']['buyers_test']:.1%} buyers. "
        "Always saying \"no purchase\" is already 84.5% accurate, so **accuracy is the wrong metric**; ROC-AUC and "
        "PR-AUC measure how well buyers are ranked above non-buyers.\n\n"
        "**The app uses LightGBM without PageValues.** PageValues is Google Analytics' value of the pages a session "
        "visited before a purchase, and the session's own purchase feeds into it, so it partly records the "
        "outcome. It isn't available *during* a session. With it the model looks great (0.93); without it, "
        "ROC-AUC is 0.77, below the 0.85 target.")
    c1, c2 = st.columns(2)
    c1.image(str(FIGURES / "calibration.png"))
    c2.image(str(FIGURES / "shap_importance.png"))


def simulation_tab(defaults):
    st.warning("**Illustrative assumptions, not measurements.** The data has no order values and no offer "
               "experiments. Change them below; the defaults live in `config/assumptions.toml`.",
               icon=":material/info:")
    c1, c2, c3 = st.columns(3)
    a = dataclasses.replace(
        defaults,
        avg_order_value=c1.slider("Average order value (€)", 20.0, 200.0, defaults.avg_order_value, 5.0),
        margin=c1.slider("Gross margin", 0.15, 0.70, defaults.margin, 0.05),
        discount_uplift=c2.slider("Discount uplift at p = 0.5 (pp)", 0.0, 0.30, defaults.discount_uplift, 0.01),
        nudge_uplift=c2.slider("Nudge uplift at p = 0.5 (pp)", 0.0, 0.10, defaults.nudge_uplift, 0.005),
        nudge_cost=c3.slider("Cost per nudge shown (€)", 0.0, 1.0, defaults.nudge_cost, 0.05),
        discount=c3.slider("Discount", 0.05, 0.30, defaults.discount, 0.05),
    )
    _, preds = load_evals()
    p, y = preds[SHIPPED].to_numpy(), preds["y"].to_numpy()
    result = compare(p, y, a)
    n = len(p)
    st.markdown("**Policy bands:** " + " · ".join(f"{ACTION_TEXT[act]} for p {lo:.2f}–{hi:.2f}"
                                                  for act, lo, hi in bands(a)))
    table = pd.DataFrame([{
        "Policy": k, "Profit (€)": r["profit"], "vs. discount nobody (€)": r["vs_nobody"],
        "per 1,000 sessions (€)": r["vs_nobody"] * 1000 / n, "Orders": r["orders"],
        "Discounts given to buyers anyway": r["discounts_given_to_buyers_anyway"],
        "Nudged": r["shares"]["nudge"], "Discounted": r["shares"]["discount"]} for k, r in result.items()])
    st.dataframe(table.style.format({"Profit (€)": "{:,.0f}", "vs. discount nobody (€)": "{:+,.0f}",
                                     "per 1,000 sessions (€)": "{:+,.0f}", "Orders": "{:,.1f}",
                                     "Discounts given to buyers anyway": "{:,.0f}", "Nudged": "{:.0%}",
                                     "Discounted": "{:.0%}"}), hide_index=True)
    st.caption(f"{n:,} test sessions. Gains count only expected extra orders; uplift is assumed, not measured, "
               "so treat this as a way to compare policies, not a forecast.")
    st.image(str(FIGURES / "policy_sensitivity.png"), caption="Default assumptions, one changed at a time")


def main():
    st.set_page_config(page_title="Purchase Propensity", page_icon=":material/shopping_cart:", layout="wide")
    st.title("Purchase Propensity")
    st.write("Will this session end in a purchase? See the probability, why, and whether to do nothing, "
             "show a nudge or offer a discount.")
    defaults = Assumptions.load()
    score, models, sim = st.tabs(["Score a session", "Model comparison", "€ simulation"])
    with score:
        score_tab(defaults)
    with models:
        models_tab()
    with sim:
        simulation_tab(defaults)


main()

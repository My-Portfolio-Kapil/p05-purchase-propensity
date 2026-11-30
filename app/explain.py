"""P5-06: per-session explanations as SHAP values, turned into plain-word reasons.

LightGBM computes exact TreeSHAP values itself (pred_contrib=True), so the app needs no shap package.
"""
import numpy as np
import pandas as pd

NAMES = {
    "Administrative": "Account pages", "Administrative_Duration": "Time on account pages",
    "Informational": "Info pages", "Informational_Duration": "Time on info pages",
    "ProductRelated": "Product pages", "ProductRelated_Duration": "Time on product pages",
    "BounceRates": "Bounce rate", "ExitRates": "Exit rate", "PageValues": "Page value",
    "SpecialDay": "Special day", "Month": "Month", "OperatingSystems": "Operating system",
    "Browser": "Browser", "Region": "Region", "TrafficType": "Traffic type",
    "VisitorType": "Visitor type", "Weekend": "Weekend",
}


def _duration(seconds):
    seconds = float(seconds)
    return f"{seconds:.0f} s" if seconds < 90 else f"{seconds / 60:.0f} min"


def describe(feature, value):
    """The session's value of a feature, in words."""
    if feature in ("Administrative", "Informational", "ProductRelated"):
        kind = {"Administrative": "account", "Informational": "info", "ProductRelated": "product"}[feature]
        n = int(value)
        return f"{n} {kind} page{'s' if n != 1 else ''} viewed"
    if feature.endswith("_Duration"):
        kind = {"Administrative": "account", "Informational": "info", "ProductRelated": "product"}[
            feature.removesuffix("_Duration")]
        return f"{_duration(value)} on {kind} pages"
    if feature == "BounceRates":
        return f"pages visited have a {float(value):.1%} bounce rate"
    if feature == "ExitRates":
        return f"pages visited have a {float(value):.1%} exit rate"
    if feature == "PageValues":
        return f"page value {float(value):.1f}"
    if feature == "SpecialDay":
        return "close to a special day (e.g. Mother's Day)" if float(value) > 0 else "not near a special day"
    if feature == "Weekend":
        return "weekend visit" if int(value) else "weekday visit"
    if feature == "Month":
        return f"visit in {value}"
    if feature == "VisitorType":
        return {"Returning_Visitor": "returning visitor", "New_Visitor": "new visitor"}.get(value, "other visitor type")
    labels = {"OperatingSystems": "operating system", "Browser": "browser", "Region": "region",
              "TrafficType": "traffic type"}
    return f"{labels[feature]} {value}"


def contributions(model, X):
    """SHAP values in log-odds per feature (DataFrame) and the base value (array), one row per session."""
    raw = model.predict(X, pred_contrib=True)
    return pd.DataFrame(raw[:, :-1], columns=X.columns, index=X.index), raw[:, -1]


def reasons(model, session, top=3):
    """Top reasons for one session (a one-row DataFrame): [{feature, text, effect, raises}, ...]."""
    shap, _ = contributions(model, session)
    row = shap.iloc[0]
    order = np.argsort(-row.abs().to_numpy())[:top]
    out = []
    for i in order:
        f = row.index[i]
        effect = float(row.iloc[i])
        out.append({"feature": f, "text": describe(f, session[f].iloc[0]), "effect": effect, "raises": effect > 0})
    return out


def sentence(reason):
    verb = "raises" if reason["raises"] else "lowers"
    text = reason["text"]
    return f"{text[0].upper()}{text[1:]}: {verb} the chance"

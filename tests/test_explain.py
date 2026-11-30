import joblib
import numpy as np
import pandas as pd

from app.data import MODELS, prepare
from app.explain import contributions, describe, reasons, sentence
from app.presets import PRESETS

SHIPPED = "without_pv_lightgbm"


def model_and_sessions():
    bundle = joblib.load(MODELS / f"{SHIPPED}.joblib")
    X = prepare(pd.DataFrame(list(PRESETS.values())))[bundle["features"]]
    return bundle["model"], X


def test_shap_values_add_up_to_the_probability():
    model, X = model_and_sessions()
    values, base = contributions(model, X)
    p = 1 / (1 + np.exp(-(values.sum(axis=1) + base)))
    assert np.allclose(p, model.predict_proba(X)[:, 1])


def test_three_reasons_sorted_by_strength():
    model, X = model_and_sessions()
    r = reasons(model, X.iloc[[0]])
    assert len(r) == 3
    assert abs(r[0]["effect"]) >= abs(r[1]["effect"]) >= abs(r[2]["effect"])
    assert sentence(r[0]).endswith(("raises the chance", "lowers the chance"))


def test_plain_words():
    assert describe("ProductRelated", 1) == "1 product page viewed"
    assert describe("ProductRelated_Duration", 1800) == "30 min on product pages"
    assert describe("Administrative_Duration", 45) == "45 s on account pages"
    assert describe("VisitorType", "New_Visitor") == "new visitor"
    assert describe("Weekend", 1) == "weekend visit"

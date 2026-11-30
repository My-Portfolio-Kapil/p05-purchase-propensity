"""Dataset, features and the train / validation / test split shared by scripts, app and tests."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CSV = DATA / "online_shoppers_intention.csv"
MODELS = ROOT / "models"
EVALS = ROOT / "evals"
FIGURES = ROOT / "docs" / "figures"
SEED = 42
TARGET = "Revenue"

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
VISITOR_TYPES = ["Returning_Visitor", "New_Visitor", "Other"]
NUMERIC = ["Administrative", "Administrative_Duration", "Informational", "Informational_Duration",
           "ProductRelated", "ProductRelated_Duration", "BounceRates", "ExitRates", "PageValues",
           "SpecialDay", "Weekend"]
# Integer codes without an order: treated as categories
CODES = {"OperatingSystems": range(1, 9), "Browser": range(1, 14), "Region": range(1, 10),
         "TrafficType": range(1, 21)}
CATEGORICAL = {"Month": MONTHS, "VisitorType": VISITOR_TYPES, **{k: list(v) for k, v in CODES.items()}}
FEATURES = NUMERIC + list(CATEGORICAL)
LEAKY = "PageValues"


def features(with_page_values=True):
    return [f for f in FEATURES if with_page_values or f != LEAKY]


def prepare(df):
    """Fixed dtypes, so a single session typed into the app is encoded like the training data."""
    out = df.copy()
    out["Weekend"] = out["Weekend"].astype(int)
    for col, cats in CATEGORICAL.items():
        out[col] = pd.Categorical(out[col], categories=cats)
    return out


def load():
    df = prepare(pd.read_csv(CSV))
    df[TARGET] = df[TARGET].astype(int)
    return df


def split(df):
    """80/20 stratified train/test, then 80/20 of train into fit/validation. Test is never used for tuning."""
    train, test = train_test_split(df, test_size=0.2, stratify=df[TARGET], random_state=SEED)
    fit, val = train_test_split(train, test_size=0.2, stratify=train[TARGET], random_state=SEED)
    return train, test, fit, val

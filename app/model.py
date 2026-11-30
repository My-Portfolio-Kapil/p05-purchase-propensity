"""The two model families: logistic regression and LightGBM, on the same features."""
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from app.data import CATEGORICAL, NUMERIC, SEED

# Counts and durations are heavily skewed: log1p before scaling for the linear model
RATES = ["BounceRates", "ExitRates", "SpecialDay", "Weekend"]


def logistic(features, C=1.0):
    numeric = [f for f in NUMERIC if f in features]
    skewed = [f for f in numeric if f not in RATES]
    plain = [f for f in numeric if f in RATES]
    cats = [f for f in CATEGORICAL if f in features]
    pre = ColumnTransformer([
        ("skewed", make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"), StandardScaler()),
         skewed),
        ("plain", StandardScaler(), plain),
        ("cat", OneHotEncoder(categories=[CATEGORICAL[c] for c in cats], handle_unknown="ignore"), cats),
    ])
    return make_pipeline(pre, LogisticRegression(C=C, max_iter=2000))


def lightgbm(num_leaves=15, min_child_samples=20, n_estimators=2000, learning_rate=0.03):
    return LGBMClassifier(num_leaves=num_leaves, min_child_samples=min_child_samples, n_estimators=n_estimators,
                          learning_rate=learning_rate, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                          random_state=SEED, verbose=-1)

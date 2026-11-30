import pandas as pd
import pytest

from app.data import CATEGORICAL, CSV, LEAKY, TARGET, features, load, prepare, split


def test_features_without_page_values():
    assert LEAKY in features(True)
    assert LEAKY not in features(False)
    assert len(features(False)) == len(features(True)) - 1


def test_prepare_keeps_all_categories_for_a_single_session():
    one = prepare(pd.DataFrame([{"Month": "Nov", "VisitorType": "New_Visitor", "OperatingSystems": 2,
                                 "Browser": 2, "Region": 1, "TrafficType": 2, "Weekend": True}]))
    for col, cats in CATEGORICAL.items():
        assert list(one[col].cat.categories) == cats
    assert one["Weekend"].iloc[0] == 1


@pytest.mark.skipif(not CSV.exists(), reason="dataset not downloaded")
def test_split_is_stratified_and_disjoint():
    df = load()
    train, test, fit, val = split(df)
    assert len(train) + len(test) == len(df)
    assert len(fit) + len(val) == len(train)
    assert not set(test.index) & set(train.index)
    assert not set(fit.index) & set(val.index)
    for part in (train, test, fit, val):
        assert part[TARGET].mean() == pytest.approx(df[TARGET].mean(), abs=0.005)

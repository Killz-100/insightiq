import numpy as np
import pandas as pd

import ml
from checks import data_warnings, reconcile
from forecast import _naive, error_band
from make_demo_data import fraud, hr


def _std(prices, dates):
    return pd.DataFrame({"price": prices, "order_date": pd.to_datetime(dates)})


def test_reconcile():
    std = _std([0.1, 0.2], ["2026-01-01", "2026-01-02"])
    assert reconcile(std, 0.3)["match"]
    assert not reconcile(std, 1.3)["match"]


def test_warnings():
    std = _std([-5, 10, 10], ["2030-01-01", "2026-01-02", "2026-01-02"])
    assert len(data_warnings(std, today="2026-12-28")) == 3


def test_error_band():
    index = pd.period_range("2024-01", periods=30, freq="M")
    band = error_band(pd.Series(np.arange(30) * 10.0, index=index), _naive)
    assert band.tolist() == [10, 20, 30]
    assert error_band(pd.Series(np.ones(13), index=index[:13]), _naive) is None


def test_cross_validation_tables():
    for table in (ml.cross_validate_attrition(hr(600), "Attrition", trees=20),
                  ml.cross_validate_fraud(fraud(3000, 60), "Class")):
        assert list(table.index) == ["Recall", "Precision", "ROC-AUC"]
        assert (table["lowest"] <= table["highest"]).all()


def test_mixed_time_zones_and_infinity():
    from mapping import parse_dates, to_number
    dates = parse_dates(pd.Series(["2024-01-01T00:00:00+05:30", "2024-03-01T00:00:00+00:00", "x"]))
    assert dates.notna().sum() == 2 and dates.dt.tz is None
    assert to_number(pd.Series([1.0, np.inf])).isna().tolist() == [False, True]


def test_models_survive_odd_columns():
    frame = hr(400)
    frame["OverTime_Yes"] = 1.0 * (frame.index % 2)
    frame["ratio"] = np.where(frame.index < 3, np.inf, 1.0 * frame.index)
    ml.train_attrition(frame, "Attrition", trees=10)
    cards = fraud(2000, 40)
    cards.loc[:2, "V1"] = np.inf
    ml.train_fraud(cards, "Class")

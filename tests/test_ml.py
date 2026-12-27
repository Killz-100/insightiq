import pandas as pd
import pytest

import ml
from make_demo_data import fraud, hr


def test_clv_formula():
    cust = pd.DataFrame({"frequency": [1, 1, 1, 2], "monetary": [100.0, 100, 100, 300]})
    assert ml.estimate_clv(cust, 0.3).tolist() == pytest.approx([40, 40, 40, 120])


def test_target_rejects_other_values():
    with pytest.raises(ValueError):
        ml.binary_target(pd.Series(["a", "b"] * 20))


def test_evaluate_counts():
    m = ml.evaluate([0, 0, 1, 1], [0.1, 0.9, 0.2, 0.8])
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (1, 1, 1, 1)


def test_attrition_model_beats_chance():
    result = ml.train_attrition(hr(), "Attrition", trees=50)
    assert result["auc"] > 0.65
    assert "Attrition" not in result["importance"].index


def test_smote_balances_training_rows_only():
    result = ml.train_fraud(fraud(5000, 50), "Class")
    assert result["after"][0] == result["after"][1]
    assert len(result["y"]) == 1000 and result["y"].sum() == 10


def test_clv_churn_floor():
    cust = pd.DataFrame({"frequency": [3, 4], "monetary": [100.0, 200]})
    assert ml.estimate_clv(cust, 0.2).tolist() == pytest.approx([100, 200])

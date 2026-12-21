import numpy as np
import pandas as pd
import pytest

from src.ttc_delay.train_duration_model import (
    compare_models,
    mae_gain_interval,
    predict_code_median,
    score,
    split_validation,
)


def test_split_validation_is_ordered_in_time():
    frame = pd.DataFrame({"event_date": ["2025-07-01", "2025-06-30", "2025-12-31"]})
    fit, validation = split_validation(frame)
    assert fit["event_date"].tolist() == ["2025-06-30"]
    assert validation["event_date"].tolist() == ["2025-07-01", "2025-12-31"]


def test_split_validation_rejects_empty_side():
    with pytest.raises(ValueError, match="No records"):
        split_validation(pd.DataFrame({"event_date": ["2025-07-01"]}))


def test_code_median_falls_back_for_unseen_code():
    fit = pd.DataFrame(
        {"incident_code": ["A", "A", "B"], "delay_minutes": [2, 4, 10]}
    )
    validation = pd.DataFrame({"incident_code": ["A", "NEW"]})
    assert predict_code_median(fit, validation).tolist() == [3, 4]


def test_score_separates_extreme_delays():
    metrics = score([5, 105], np.array([4.0, 5.0]))
    assert metrics["mae_minutes"] == 50.5
    assert metrics["mae_under_60_minutes"] == 1


def test_gain_interval_is_positive_for_a_uniformly_better_model():
    validation = pd.DataFrame(
        {"event_date": ["2025-07-01", "2025-07-02"], "delay_minutes": [5, 5]}
    )
    low, high = mae_gain_interval(
        validation, np.array([7.0, 7.0]), np.array([6.0, 6.0]), draws=50
    )
    assert low == high == 1


def test_compare_models_handles_unseen_and_missing_categories():
    rows = 200
    frame = pd.DataFrame(
        {
            "event_date": ["2025-01-01"] * 150 + ["2025-08-01"] * 50,
            "delay_minutes": [3, 9] * (rows // 2),
            "hour": [8, 17] * (rows // 2),
            "weekday": "Monday",
            "month": 1,
            "line": "YU",
            "station": "UNION STATION",
            "incident_code": ["A", "B"] * (rows // 2),
            "bound": ["N", None] * (rows // 2),
        }
    )
    frame.loc[rows - 1, "incident_code"] = "NEW"
    results = compare_models(frame).set_index("model")
    assert results["mae_minutes"].notna().all()
    assert (
        results.loc["boosting", "mae_minutes"]
        < results.loc["global_median", "mae_minutes"]
    )

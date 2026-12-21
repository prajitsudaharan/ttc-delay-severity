import numpy as np
import pandas as pd

from src.ttc_delay.delay_probability import (
    FEATURE_SETS,
    FOLD_STARTS,
    brier_gain_interval,
    forward_predictions,
)


def make_table():
    hours = pd.date_range("2024-07-01", "2025-12-31 23:00", freq="6h")
    table = pd.DataFrame({"hour_start": hours, "line": "YU"})
    table["hour"] = hours.hour
    table["month"] = hours.month
    table["delayed"] = np.random.default_rng(0).integers(0, 2, len(table))
    for columns in FEATURE_SETS.values():
        for column in columns:
            table[column] = 0.0
    return table


def test_predictions_do_not_depend_on_later_outcomes():
    table = make_table()
    changed = table.copy()
    later = changed["hour_start"].ge(FOLD_STARTS[1])
    changed.loc[later, "delayed"] = 1 - changed.loc[later, "delayed"]
    first = table["hour_start"].between(FOLD_STARTS[0], FOLD_STARTS[1], "left").sum()
    names = ["historical_line_rate", *FEATURE_SETS]
    pd.testing.assert_frame_equal(
        forward_predictions(table)[names].head(first),
        forward_predictions(changed)[names].head(first),
    )


def test_every_2025_row_is_predicted_once():
    predictions = forward_predictions(make_table())
    assert predictions["hour_start"].is_unique
    assert predictions["hour_start"].dt.year.unique().tolist() == [2025]


def test_brier_gain_is_positive_for_a_better_model():
    predictions = pd.DataFrame(
        {
            "hour_start": pd.to_datetime(["2025-01-01", "2025-01-02"]),
            "delayed": [1, 0],
            "good": [1.0, 0.0],
            "poor": [0.5, 0.5],
        }
    )
    assert brier_gain_interval(predictions, "good", "poor", draws=20).tolist() == [1, 1]

import pandas as pd
import pytest

from src.ttc_delay.cause_groups import CAUSE_GROUPS_PATH
from src.ttc_delay.final_test import evaluate, predict_test_period


def make_delays():
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-03-01"] * 40 + ["2026-03-01"] * 6),
            "code": ["A", "B"] * 20 + ["A", "B", "SUL", "A", "B", "SUL"],
            "cause_group": ["Medical", "Signals"] * 20
            + ["Medical", "Signals", "Unidentified code (SUL)"] * 2,
            "severe": [1, 0] * 20 + [1, 0, 1, 1, 0, 0],
        }
    )


def test_new_code_gets_the_overall_training_rate():
    predictions = predict_test_period(make_delays())
    new = predictions[predictions["code"].eq("SUL")]
    assert new["incident_code"].tolist() == [0.5, 0.5]
    assert new["group_rate"].tolist() == [0.5, 0.5]


def test_test_outcomes_do_not_affect_predictions():
    delays = make_delays()
    changed = delays.copy()
    changed.loc[changed["date"].ge("2026-01-01"), "severe"] = 0
    pd.testing.assert_series_equal(
        predict_test_period(delays)["incident_code"],
        predict_test_period(changed)["incident_code"],
    )


def test_results_are_reported_with_and_without_the_new_code():
    results, _ = evaluate(make_delays())
    assert results.groupby("subset")["delays"].first().to_dict() == {
        "all_delays": 6,
        "without_SUL": 4,
    }


def test_missing_test_period_is_an_error():
    with pytest.raises(ValueError, match="training and a test period"):
        predict_test_period(make_delays().head(40))


def test_new_code_has_its_own_group():
    groups = pd.read_csv(CAUSE_GROUPS_PATH, keep_default_na=False)
    group = groups.set_index("code").loc["SUL", "group"]
    assert groups["group"].eq(group).sum() == 1

import numpy as np
import pandas as pd
import pytest

from src.ttc_delay.severity_model import (
    SHRINKAGE,
    combine_rare_codes,
    forward_predictions,
    predict_from_causes,
    prepare_delays,
    severity_by_code,
    summarize,
)


def test_prepare_delays_keeps_five_minutes_and_marks_fifteen_as_severe():
    incidents = pd.DataFrame(
        {
            "Date": "2024-01-01",
            "Time": "08:30:00",
            "Min Delay": [4, 5, 14, 15],
            "Code": " a ",
            "canonical_line": "YU",
            "Station": "UNION STATION",
        }
    )
    groups = pd.DataFrame({"code": ["A"], "group": ["Medical"]})
    delays = prepare_delays(incidents, groups)
    assert delays["severe"].tolist() == [0, 0, 1]
    assert delays["code"].unique().tolist() == ["A"]
    assert delays["hour"].unique().tolist() == [8]


def test_rare_codes_lean_on_group_and_unseen_codes_use_it():
    fit = pd.DataFrame(
        {
            "code": ["COMMON"] * 1000 + ["RARE"],
            "cause_group": "Medical",
            "severe": [0] * 1000 + [1],
        }
    )
    new = pd.DataFrame(
        {"code": ["COMMON", "RARE", "NEW"], "cause_group": "Medical"}
    )
    result = predict_from_causes(fit, new)
    group = result.loc[0, "cause_group"]
    assert result.loc[1, "incident_code"] == pytest.approx(
        (1 + SHRINKAGE * group) / (1 + SHRINKAGE)
    )
    assert result.loc[1, "incident_code"] < 0.1
    assert result.loc[2, "incident_code"] == group


def make_delays():
    dates = pd.date_range("2024-07-01", "2025-12-31", freq="12h").normalize()
    rng = np.random.default_rng(0)
    code = rng.choice(["A", "B"], len(dates))
    return pd.DataFrame(
        {
            "date": dates,
            "code": code,
            "cause_group": "Medical",
            "severe": (rng.random(len(dates)) < np.where(code == "A", 0.8, 0.1)) * 1,
            "line": "YU",
            "hour": 8,
            "weekday": dates.day_name(),
            "month": dates.month,
            "station_clean": "UNION",
            "location_type": "station",
        }
    )


def test_predictions_do_not_depend_on_later_outcomes():
    delays = make_delays()
    changed = delays.copy()
    later = changed["date"].ge("2025-04-01")
    changed.loc[later, "severe"] = 1 - changed.loc[later, "severe"]
    columns = ["cause_group_prediction", "incident_code", "code_time_and_place"]
    first = delays["date"].between("2025-01-01", "2025-03-31").sum()
    pd.testing.assert_frame_equal(
        forward_predictions(delays)[columns].head(first),
        forward_predictions(changed)[columns].head(first),
    )


def test_codes_beat_a_group_that_mixes_different_codes():
    results = summarize(forward_predictions(make_delays())).set_index("model")
    assert results.loc["incident_code", "auc"] > results.loc["cause_group", "auc"]
    assert results.loc["incident_code", "brier_gain_vs_group_low"] > 0


def test_severity_by_code_matches_the_model():
    delays = make_delays()
    table = severity_by_code(delays)
    assert table["delays"].sum() == len(delays)
    assert table["severe"].sum() == delays["severe"].sum()
    predicted = predict_from_causes(delays, delays)["incident_code"]
    assert predicted.tolist() == pytest.approx(
        delays["code"].map(table["estimate"]).tolist()
    )


def test_combining_rare_codes_keeps_every_delay():
    table = pd.DataFrame(
        {
            "description": ["Common", "Rare 1", "Rare 2"],
            "delays": [100, 10, 30],
            "severe": [20, 5, 3],
            "estimate": [0.2, 0.4, 0.2],
        }
    )
    result = combine_rare_codes(table, 50)
    assert result["description"].tolist() == ["Common", "Less common types (2)"]
    assert result["delays"].tolist() == [100, 40]
    assert result["severe"].sum() == table["severe"].sum()
    assert result["estimate"].tolist() == pytest.approx([0.2, 0.25])
    assert len(combine_rare_codes(table, 1)) == 3

from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest


def metrics(app):
    return {metric.label: metric.value for metric in app.metric}


@pytest.fixture
def app(tmp_path, monkeypatch):
    """Run the app in a folder holding a small, made-up incident table."""
    folder = tmp_path / "data"
    (folder / "processed").mkdir(parents=True)
    (folder / "reference").mkdir()
    rows = [("A", 20)] * 10 + [("A", 6)] * 30 + [("B", 7)] * 3
    incidents = pd.DataFrame(rows, columns=["Code", "Min Delay"]).assign(
        Date="2025-01-01", Time="08:00:00", canonical_line="YU", Station="UNION"
    )
    held_out = incidents.head(5).assign(Date="2026-01-01")
    pd.concat([incidents, held_out]).to_csv(
        folder / "processed/ttc-subway-2024-2026.csv", index=False
    )
    pd.DataFrame(
        {
            "code": ["A", "B"],
            "description": ["Common", "Not in codebook"],
            "group": ["Medical", "Signals"],
        }
    ).to_csv(folder / "reference/cause_groups.csv", index=False)
    (folder / "processed/modeling").mkdir()
    # Monday January 6, 2025: the 8:00 hour is delayed on one of two Mondays.
    pd.DataFrame(
        {
            "line": "YU",
            "hour_start": ["2025-01-06 08:00", "2025-01-13 08:00", "2025-01-06 09:00"],
            "hour": [8, 8, 9],
            "delayed": [1, 0, 0],
        }
    ).to_csv(folder / "processed/modeling/line_hours.csv", index=False)
    final_test = tmp_path / "reports/final_test"
    final_test.mkdir(parents=True)
    pd.DataFrame(
        {
            "subset": "all_delays",
            "model": ["overall_rate", "group_rate", "incident_code"],
            "delays": 1000,
            "actual_rate": 0.1,
            "mean_prediction": 0.125,
            "brier": [0.3, 0.2, 0.1],
            "auc": [0.5, 0.6, 0.7],
        }
    ).to_csv(final_test / "results.csv", index=False)
    pd.DataFrame(
        {
            "incident_code": ["(-0.001, 0.05]", "(0.05, 0.1]"],
            "delays": [600, 400],
            "predicted": [0.03, 0.08],
            "actual": [0.02, 0.09],
        }
    ).to_csv(final_test / "calibration.csv", index=False)
    path = Path(__file__).parents[1] / "app.py"
    monkeypatch.chdir(tmp_path)
    return AppTest.from_file(str(path), default_timeout=60)


def pick(app, label):
    return next(box for box in app.selectbox if box.label == label)


def test_cause_group_narrows_the_incident_list(app):
    app.run()
    assert len(pick(app, "Incident type").options) == 2
    pick(app, "Cause group").select("Signals").run()
    assert not app.exception
    assert pick(app, "Incident type").options == ["Unidentified code B"]


def test_page_shows_counts_without_2026(app):
    app.run()
    assert not app.exception
    assert metrics(app)["Past delays of 5+ min"] == "40"
    assert metrics(app)["Of those, reached 15+ min"] == "10"
    assert not app.warning


def test_overview_measures_severe_delays_and_their_minutes(app):
    app.run()
    # 10 of 43 delays are severe: 200 of 401 minutes.
    assert metrics(app)["Delays of 5+ min that reach 15 min"] == "23%"
    assert metrics(app)["Their share of the minutes lost"] == "50%"


def test_rare_type_shows_a_warning(app):
    app.run()
    pick(app, "Incident type").select("B").run()
    assert not app.exception
    assert metrics(app)["Past delays of 5+ min"] == "3"
    assert "Only 3 past delays" in app.warning[0].value


def test_patterns_page_weights_hours_and_finds_the_peak(app):
    app.run()
    assert metrics(app)["Average across the day"] == "33%"
    assert metrics(app)["Highest hour"] == "8 am (50%)"
    app.radio[0].set_value("Weekend").run()
    assert not app.exception
    assert "no hours to show" in app.info[0].value


def test_trust_page_reports_the_overestimate(app):
    app.run()
    assert metrics(app)["Predicted severe"] == "12.5%"
    assert metrics(app)["Actually severe"] == "10.0%"


def test_missing_data_shows_instructions(app, tmp_path):
    (tmp_path / "data/processed/ttc-subway-2024-2026.csv").unlink()
    app.run()
    assert not app.exception
    assert "hasn't been built" in app.error[0].value

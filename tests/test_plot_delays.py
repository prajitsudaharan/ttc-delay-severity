import pandas as pd
import pytest

from src.ttc_delay.plot_delays import minutes_by_cause, rate_by_hour


def test_after_midnight_belongs_to_previous_service_day():
    # Saturday 1:00 is Friday service; Monday 1:00 is Sunday service.
    starts = pd.to_datetime(["2024-01-06 01:00", "2024-01-08 01:00"])
    table = pd.DataFrame(
        {"line": "YU", "hour_start": starts, "hour": 1, "delayed": [1, 0]}
    )
    rates = rate_by_hour(table).set_index("day_type")["rate"]
    assert rates.to_dict() == {"Weekday": 1, "Weekend": 0}


def test_minutes_by_cause_keeps_codes_missing_from_codebook():
    incidents = pd.DataFrame({"Code": ["A", "a ", "B"], "Min Delay": [3, 3, 4]})
    codebook = pd.DataFrame({"Code": ["A"], "description": ["Example"]})
    causes = minutes_by_cause(incidents, codebook)
    assert causes["cause"].tolist() == ["Example", "Code B"]
    assert causes["share"].tolist() == pytest.approx([0.6, 0.4])

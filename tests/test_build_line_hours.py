import pandas as pd
import pytest

from src.ttc_delay.build_line_hours import build_line_hours, is_operating_hour


def make_incidents(rows):
    return pd.DataFrame(
        rows, columns=["Date", "Time", "Min Delay", "canonical_line"]
    )


@pytest.fixture
def table():
    # 2024-01-06 is a Saturday and 2024-01-07 a Sunday.
    incidents = make_incidents(
        [
            ("2024-01-06", "09:10:00", 0, "YU"),
            ("2024-01-06", "10:10:00", 4, "YU"),
            ("2024-01-06", "11:10:00", 5, "YU"),
            ("2024-01-06", "11:20:00", 8, "YU"),
            ("2024-01-06", "13:50:00", 80, "BD"),
            ("2024-01-07", "12:00:00", 0, "BD"),
        ]
    )
    return build_line_hours(incidents).set_index(["line", "hour_start"])


def test_every_line_has_every_operating_hour_once(table):
    assert table.index.is_unique
    # Saturday: 0-1 and 5-23 (21 hours). Sunday: 0-1 and 8-23 (18 hours).
    assert table.groupby("line").size().to_dict() == {"BD": 39, "SHP": 39, "YU": 39}


def test_zero_and_short_delays_are_incidents_but_not_delays(table):
    for hour in ("2024-01-06 09:00", "2024-01-06 10:00"):
        row = table.loc[("YU", pd.Timestamp(hour))]
        assert row["incident_records"] == 1
        assert row["delayed"] == 0


def test_delays_in_the_same_hour_are_combined(table):
    row = table.loc[("YU", pd.Timestamp("2024-01-06 11:00"))]
    assert row["delayed"] == 1
    assert row["delay_count"] == 2
    assert row["longest_delay_minutes"] == 8
    assert row["total_delay_minutes"] == 13


def test_long_delay_marks_later_hours_as_carryover(table):
    # 13:50 plus 80 minutes ends at 15:10.
    flags = table.loc["BD"]["carryover"]
    assert flags[flags].index.tolist() == [
        pd.Timestamp("2024-01-06 14:00"),
        pd.Timestamp("2024-01-06 15:00"),
    ]
    assert table.loc[("BD", pd.Timestamp("2024-01-06 14:00")), "delayed"] == 0


def test_days_without_any_record_are_flagged(table):
    days = table["line_day_has_records"]
    assert not days.loc["SHP"].any()
    assert days.loc[("BD", pd.Timestamp("2024-01-07 09:00"))]
    assert not days.loc[("YU", pd.Timestamp("2024-01-07 09:00"))]


def test_delay_ending_on_the_hour_does_not_carry_over():
    result = build_line_hours(make_incidents([("2024-01-06", "09:50:00", 10, "YU")]))
    assert not result["carryover"].any()


def test_sunday_service_starts_later():
    hours = pd.Series(
        pd.to_datetime(["2024-01-06 05:00", "2024-01-07 05:00", "2024-01-07 08:00"])
    )
    assert is_operating_hour(hours).tolist() == [True, False, True]


def test_missing_values_are_rejected():
    with pytest.raises(ValueError, match="must not be missing"):
        build_line_hours(make_incidents([("2024-01-06", "09:00:00", None, "YU")]))

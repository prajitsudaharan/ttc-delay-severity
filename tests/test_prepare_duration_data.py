import pandas as pd

from src.ttc_delay.prepare_duration_data import build_duration_splits


def test_build_duration_splits_uses_positive_delays_and_future_year_holdout():
    frame = pd.DataFrame(
        {
            "Date": [
                "2025-12-31",
                "2025-12-31",
                "2026-01-01",
                "2026-11-30",
            ],
            "Time": ["23:30:00", "23:45:00", "00:15:00", "07:00:00"],
            "Station": ["YONGE", "YONGE", "FINCH", "DUNDAS"],
            "Code": ["SUDP", "ZERO", "UNMATCHED", "MUI"],
            "Min Delay": [5, 0, 10, 3],
            "Min Gap": [8, 0, 12, 5],
            "Bound": ["N", None, "S", "N"],
            "canonical_line": ["YU", "YU", "YU", "YU"],
            "duplicate_candidate": [True, False, False, False],
            "Vehicle": [1234, 0, 5678, 9012],
            "_id": [None, None, 101, 102],
        }
    )

    train, test = build_duration_splits(frame)

    assert train["delay_minutes"].tolist() == [5]
    assert test["delay_minutes"].tolist() == [10, 3]
    assert train.iloc[0]["duplicate_candidate"]
    assert test.iloc[0]["incident_code"] == "UNMATCHED"
    assert test["event_date"].min() >= "2026-01-01"
    assert train["event_date"].max() < "2026-01-01"
    assert not {"Min Gap", "Vehicle", "_id"}.intersection(train.columns)


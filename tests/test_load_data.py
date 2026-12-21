import pandas as pd

from src.ttc_delay.load_data import canonical_line, pool_sources


def test_canonical_line_normalizes_subway_labels():
    assert canonical_line("YU") == "YU"
    assert canonical_line("YUS") == "YU"
    assert canonical_line("BD") == "BD"
    assert canonical_line("SHP") == "SHP"
    assert canonical_line("YU/BD") == "MULTI"
    assert canonical_line("YUS/BD") == "MULTI"
    assert canonical_line("BLOOR DANFORTH") == "OTHER"


def test_pool_sources_rejects_missing_required_columns(tmp_path):
    frame = pd.DataFrame({"Date": ["2024/01/01"]})
    path = tmp_path / "bad.csv"
    frame.to_csv(path, index=False)

    try:
        pool_sources([path])
    except ValueError as error:
        assert "missing required columns" in str(error)
    else:
        raise AssertionError("Expected ValueError")


def test_pool_sources_flags_repeated_incident_fields_without_dropping_rows(tmp_path):
    frame = pd.DataFrame(
        {
            "Date": ["2024/01/01", "2024/01/01"],
            "Time": ["02:00", "02:00"],
            "Day": ["Monday", "Monday"],
            "Station": ["YONGE STATION", "YONGE STATION"],
            "Code": ["MUI", "MUI"],
            "Min Delay": [5, 5],
            "Min Gap": [6, 6],
            "Bound": ["N", "N"],
            "Line": ["YU", "YU"],
            "Vehicle": [123, 123],
            "_id": [10, 11],
        }
    )
    path = tmp_path / "repeated.csv"
    frame.to_csv(path, index=False)

    pooled = pool_sources([path])

    assert len(pooled) == 2
    assert pooled["duplicate_candidate"].all()

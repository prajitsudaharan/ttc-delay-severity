import pandas as pd

from src.ttc_delay.explore_data import build_eda_tables, load_subway_codebook


def test_build_eda_tables_profiles_positive_delays_and_source_quality():
    frame = pd.DataFrame(
        {
            "Date": ["2024-01-01", "2024-01-01", "2024-01-02"],
            "Time": ["02:00:00", "06:30:00", "06:31:00"],
            "Day": ["Monday", "Monday", "Tuesday"],
            "Code": ["A", "A", "B"],
            "Min Delay": [0, 5, 10],
            "canonical_line": ["YU", "YU", "BD"],
            "duplicate_candidate": [True, False, False],
        }
    )

    tables = build_eda_tables(frame)
    overview = tables["overview"].iloc[0]
    year = tables["by_year"].iloc[0]
    early_hour = tables["by_hour"].set_index("hour").loc[2]

    assert overview["zero_delay_records"] == 1
    assert overview["zero_delay_rate"] == 1 / 3
    assert overview["positive_delay_median"] == 7.5
    assert overview["duplicate_candidate_rows"] == 1
    assert overview["reported_day_mismatches"] == 0
    assert len(tables["duplicate_candidates"]) == 1
    assert tables["duplicate_candidates"].iloc[0]["Time"] == "02:00:00"
    assert year["records"] == 3
    assert year["positive_delay_p90"] == 9.5
    assert early_hour["zero_delay_rate"] == 1


def test_build_eda_tables_adds_codebook_descriptions_without_dropping_unmatched():
    frame = pd.DataFrame(
        {
            "Date": ["2024-01-01", "2024-01-02"],
            "Time": ["06:30:00", "06:31:00"],
            "Day": ["Monday", "Tuesday"],
            "Code": [" A ", "B"],
            "Min Delay": [0, 5],
            "canonical_line": ["YU", "BD"],
            "duplicate_candidate": [False, False],
        }
    )
    codebook = pd.DataFrame({"Code": ["A"], "description": ["Example incident"]})

    by_code = build_eda_tables(frame, codebook)["by_code"].set_index("Code")

    assert by_code.loc[" A ", "description"] == "Example incident"
    assert pd.isna(by_code.loc["B", "description"])


def test_load_subway_codebook_skips_header_row(tmp_path):
    path = tmp_path / "codes.xlsx"
    rows = [
        [None, None, None, None],
        [None, None, "SUB RMENU CODE", "CODE DESCRIPTION"],
        [None, 1, "EUAC ", "Air Conditioning"],
    ]
    pd.DataFrame(rows).to_excel(path, sheet_name="Sheet 1", header=False, index=False)

    codebook = load_subway_codebook(path)

    assert codebook["Code"].tolist() == ["EUAC"]

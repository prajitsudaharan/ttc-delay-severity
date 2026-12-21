from pathlib import Path
import argparse

import pandas as pd


REQUIRED_COLUMNS = [
    "Date",
    "Time",
    "Day",
    "Code",
    "Min Delay",
    "canonical_line",
    "duplicate_candidate",
]
WEEKDAYS = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]


def _group_profile(df, column):
    profile = (
        df.groupby(column, dropna=False)
        .agg(
            records=("Min Delay", "size"),
            zero_delay_records=("zero_delay", "sum"),
            positive_delay_median=("positive_delay", "median"),
            positive_delay_p90=("positive_delay", lambda values: values.quantile(0.9)),
        )
        .reset_index()
    )
    profile["zero_delay_rate"] = (
        profile["zero_delay_records"] / profile["records"]
    )
    return profile


def load_subway_codebook(path):
    codebook = pd.read_excel(path, sheet_name="Sheet 1", header=None, usecols=[2, 3])
    codebook.columns = ["Code", "description"]
    codebook["Code"] = codebook["Code"].astype("string").str.strip().str.upper()
    codebook["description"] = codebook["description"].astype("string").str.strip()
    codebook = codebook.dropna(subset=["Code", "description"])
    # Real codes are a single word; this also drops the sheet's header row.
    codebook = codebook[
        codebook["Code"].str.fullmatch(r"[A-Z0-9]+") & codebook["description"].ne("")
    ].drop_duplicates()

    conflicting_codes = codebook.groupby("Code")["description"].nunique()
    if conflicting_codes.gt(1).any():
        conflicts = conflicting_codes[conflicting_codes.gt(1)].index.tolist()
        raise ValueError(f"Subway codebook has conflicting descriptions: {conflicts}")

    return codebook.drop_duplicates("Code").reset_index(drop=True)


def build_eda_tables(frame, codebook=None):
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in frame]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    data = frame.copy()
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data["Time"] = pd.to_datetime(
        data["Time"].astype("string"),
        format="mixed",
        errors="coerce",
    )
    data["Min Delay"] = pd.to_numeric(data["Min Delay"], errors="coerce")

    if data["Date"].isna().any():
        raise ValueError("Date contains missing or invalid values")
    if data["Time"].isna().any():
        raise ValueError("Time contains missing or invalid values")
    if data["Min Delay"].isna().any() or data["Min Delay"].lt(0).any():
        raise ValueError("Min Delay contains missing or negative values")

    duplicate_text = data["duplicate_candidate"].astype("string").str.casefold()
    if not duplicate_text.isin({"true", "false"}).all():
        raise ValueError("duplicate_candidate must contain only true or false values")
    data["duplicate_candidate"] = duplicate_text.eq("true")

    data["zero_delay"] = data["Min Delay"].eq(0)
    data["positive_delay"] = data["Min Delay"].where(data["Min Delay"].gt(0))
    data["year"] = data["Date"].dt.year
    data["month"] = data["Date"].dt.to_period("M").astype("string")
    data["weekday"] = data["Date"].dt.day_name()
    data["hour"] = data["Time"].dt.hour

    positive_delays = data.loc[data["positive_delay"].notna(), "positive_delay"]
    expected_weekday = data["Date"].dt.day_name().str.casefold()
    reported_weekday = data["Day"].astype("string").str.strip().str.casefold()
    weekday_mismatches = reported_weekday.ne(expected_weekday).fillna(True)

    overview = pd.DataFrame(
        [
            {
                "records": len(data),
                "coverage_start": data["Date"].min().date(),
                "coverage_end": data["Date"].max().date(),
                "zero_delay_records": int(data["zero_delay"].sum()),
                "zero_delay_rate": data["zero_delay"].mean(),
                "positive_delay_records": len(positive_delays),
                "positive_delay_median": positive_delays.median(),
                "positive_delay_p90": positive_delays.quantile(0.9),
                "duplicate_candidate_rows": int(duplicate_text.eq("true").sum()),
                "reported_day_mismatches": int(weekday_mismatches.sum()),
            }
        ]
    )

    by_weekday = _group_profile(data, "weekday")
    by_weekday["weekday"] = pd.Categorical(
        by_weekday["weekday"],
        categories=WEEKDAYS,
        ordered=True,
    )
    by_weekday = by_weekday.sort_values("weekday").reset_index(drop=True)

    by_code = _group_profile(data, "Code").sort_values(
        "records", ascending=False
    )
    if codebook is not None:
        if not {"Code", "description"}.issubset(codebook.columns):
            raise ValueError("Codebook must contain Code and description columns")
        codebook = codebook[["Code", "description"]].copy()
        codebook["Code"] = codebook["Code"].astype("string").str.strip().str.upper()
        by_code["code_key"] = (
            by_code["Code"].astype("string").str.strip().str.upper()
        )
        by_code = by_code.merge(
            codebook,
            left_on="code_key",
            right_on="Code",
            how="left",
            suffixes=("", "_codebook"),
        )
        by_code = by_code.drop(columns=["code_key", "Code_codebook"])

    return {
        "overview": overview,
        "missing_values": (
            frame.isna().sum().rename_axis("field").reset_index(name="missing_values")
        ),
        "duplicate_candidates": frame.loc[duplicate_text.eq("true")].copy(),
        "by_year": _group_profile(data, "year").sort_values("year"),
        "by_month": _group_profile(data, "month").sort_values("month"),
        "by_weekday": by_weekday,
        "by_hour": _group_profile(data, "hour").sort_values("hour"),
        "by_line": _group_profile(data, "canonical_line").sort_values(
            "records", ascending=False
        ),
        "by_code": by_code,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Create descriptive summaries of pooled TTC subway delay records."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/ttc-subway-2024-2026.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/eda"),
    )
    parser.add_argument(
        "--codebook",
        type=Path,
        default=Path("data/raw/ttc-subway-delay-codes.xlsx"),
    )
    args = parser.parse_args()

    codebook = load_subway_codebook(args.codebook)
    tables = build_eda_tables(pd.read_csv(args.input), codebook)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(args.output_dir / f"{name}.csv", index=False)

    print("Overview:")
    print(tables["overview"].to_string(index=False))
    print("\nMost frequent delay codes:")
    print(tables["by_code"].head(10).to_string(index=False))
    print(f"\nSummary tables written to: {args.output_dir}")


if __name__ == "__main__":
    main()

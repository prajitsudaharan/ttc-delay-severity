from pathlib import Path
import argparse

import pandas as pd


TEST_START_DATE = pd.Timestamp("2026-01-01")
REQUIRED_COLUMNS = [
    "Date",
    "Time",
    "Station",
    "Code",
    "Min Delay",
    "Bound",
    "canonical_line",
    "duplicate_candidate",
]


def build_duration_splits(frame, test_start_date=TEST_START_DATE):
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in frame]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    data = frame.copy()
    dates = pd.to_datetime(data["Date"], errors="coerce")
    times = pd.to_datetime(
        data["Time"].astype("string"),
        format="mixed",
        errors="coerce",
    )
    delay = pd.to_numeric(data["Min Delay"], errors="coerce")

    if dates.isna().any():
        raise ValueError("Date contains missing or invalid values")
    if times.isna().any():
        raise ValueError("Time contains missing or invalid values")
    if delay.isna().any() or delay.lt(0).any():
        raise ValueError("Min Delay contains missing or negative values")

    duplicate_text = data["duplicate_candidate"].astype("string").str.casefold()
    if not duplicate_text.isin({"true", "false"}).all():
        raise ValueError("duplicate_candidate must contain only true or false values")

    positive = delay.gt(0)
    if not positive.any():
        raise ValueError("No positive-delay records are available")

    duration_data = pd.DataFrame(
        {
            "event_date": dates.dt.strftime("%Y-%m-%d"),
            "delay_minutes": delay,
            "hour": times.dt.hour,
            "weekday": dates.dt.day_name(),
            "month": dates.dt.month,
            "line": data["canonical_line"].astype("string"),
            "station": data["Station"].astype("string").str.strip().str.upper(),
            "incident_code": data["Code"].astype("string").str.strip().str.upper(),
            "bound": data["Bound"].astype("string").str.strip().str.upper(),
            "duplicate_candidate": duplicate_text.eq("true"),
        },
        index=data.index,
    )
    duration_data = duration_data.loc[positive]

    split_date = pd.Timestamp(test_start_date).normalize()
    event_dates = pd.to_datetime(duration_data["event_date"])
    train = duration_data.loc[event_dates.lt(split_date)].reset_index(drop=True)
    test = duration_data.loc[event_dates.ge(split_date)].reset_index(drop=True)

    if train.empty:
        raise ValueError(
            f"No positive-delay training records before {split_date.date()}"
        )
    if test.empty:
        raise ValueError(
            f"No positive-delay test records on or after {split_date.date()}"
        )

    return train, test


def main():
    parser = argparse.ArgumentParser(
        description="Prepare positive-delay records for temporal duration modeling."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/ttc-subway-2024-2026.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/modeling"),
    )
    args = parser.parse_args()

    train, test = build_duration_splits(pd.read_csv(args.input))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.output_dir / "duration_train.csv"
    test_path = args.output_dir / "duration_test.csv"
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)

    print(
        f"Training: {len(train)} positive-delay records "
        f"({train['event_date'].min()} to {train['event_date'].max()})"
    )
    print(
        f"Test: {len(test)} positive-delay records "
        f"({test['event_date'].min()} to {test['event_date'].max()})"
    )
    print(f"Training median delay: {train['delay_minutes'].median():.1f} minutes")
    print(f"Test median delay: {test['delay_minutes'].median():.1f} minutes")
    print(f"Outputs: {train_path}, {test_path}")


if __name__ == "__main__":
    main()

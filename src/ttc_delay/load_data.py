from pathlib import Path
import argparse
import re

import pandas as pd


EXPECTED_COLUMNS = [
    "Date",
    "Time",
    "Day",
    "Station",
    "Code",
    "Min Delay",
    "Min Gap",
    "Bound",
    "Line",
    "Vehicle",
]
SUBWAY_LINES = {"YU", "BD", "SHP"}


def canonical_line(value):
    if pd.isna(value):
        return pd.NA
    text = re.sub(r"\s+", "", str(value).upper())
    if text in {"YU", "YUS", "LINE1"}:
        return "YU"
    if text == "BD":
        return "BD"
    if text in {"SHP", "SHEP"}:
        return "SHP"
    if "/" in text or "AND" in text:
        return "MULTI"
    return "OTHER"


def validate_schema(df, source):
    missing = [column for column in EXPECTED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"{source}: missing required columns: {missing}")


def load_source(path):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    elif path.suffix.lower() == ".xlsx":
        df = pd.read_excel(path, sheet_name="Subway")
    else:
        raise ValueError(f"Unsupported input format: {path}")

    validate_schema(df, path)
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"], format="mixed", errors="coerce")
    df["Time"] = df["Time"].astype("string")
    df["Time"] = pd.to_datetime(df["Time"], format="%H:%M", errors="coerce").dt.time

    for column in ["Min Delay", "Min Gap", "Vehicle"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    if df["Date"].isna().any():
        raise ValueError(f"{source_name(path)}: contains invalid dates")
    if df["Time"].isna().any():
        raise ValueError(f"{source_name(path)}: contains invalid times")
    if (df["Min Delay"] < 0).any() or (df["Min Gap"] < 0).any():
        raise ValueError(f"{source_name(path)}: contains negative delay or gap values")

    df["source_file"] = path.name
    df["canonical_line"] = df["Line"].map(canonical_line)
    df["source_year"] = df["Date"].dt.year
    return df


def source_name(path):
    return Path(path).name


def pool_sources(paths, subway_only=True):
    frames = [load_source(path) for path in paths]
    pooled = pd.concat(frames, ignore_index=True)
    pooled["duplicate_candidate"] = pooled.duplicated(
        subset=EXPECTED_COLUMNS,
        keep=False,
    )

    if subway_only:
        pooled = pooled[pooled["canonical_line"].isin(SUBWAY_LINES)].copy()
    return pooled


def main():
    parser = argparse.ArgumentParser(description="Pool TTC subway delay incident CSV/XLSX files.")
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/processed/ttc-subway-2024-2026.csv"))
    parser.add_argument("--include-other-lines", action="store_true")
    args = parser.parse_args()

    pooled = pool_sources(args.sources, subway_only=not args.include_other_lines)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pooled.to_csv(args.output, index=False)

    print(f"Rows written: {len(pooled)}")
    print(f"Coverage: {pooled['Date'].min().date()} to {pooled['Date'].max().date()}")
    print("Rows by source year:")
    print(pooled["source_year"].value_counts().sort_index().to_string())
    print("Canonical line counts:")
    print(pooled["canonical_line"].value_counts(dropna=False).to_string())
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()

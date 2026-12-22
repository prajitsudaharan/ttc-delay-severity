"""Build one row per subway line per operating hour.

The source only lists incidents, so hours without a delay have to be constructed.
A "no delay" row means that no delay of at least DELAY_THRESHOLD_MINUTES was
recorded as starting on that line in that hour. This assumes the TTC logs
delays consistently.
"""

from pathlib import Path
import argparse

import pandas as pd


DELAY_THRESHOLD_MINUTES = 5
LINES = ["YU", "BD", "SHP"]
REQUIRED_COLUMNS = ["Date", "Time", "Min Delay", "canonical_line"]
KEYS = ["line", "hour_start"]


def is_operating_hour(timestamps):
    """Approximate service hours, chosen from where recorded delays occur.

    Service runs past midnight, so 0:00-1:59 counts on every day. It starts
    around 5:00 from Monday to Saturday and 8:00 on Sunday. Holidays, which may
    start later, are not handled yet.
    """
    hour = timestamps.dt.hour
    first_hour = timestamps.dt.day_of_week.eq(6).map({True: 8, False: 5})
    return hour.le(1) | hour.ge(first_hour)


def _load_incidents(frame):
    missing = [column for column in REQUIRED_COLUMNS if column not in frame]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    incidents = pd.DataFrame(
        {
            "line": frame["canonical_line"],
            "start": pd.to_datetime(
                frame["Date"].astype(str) + " " + frame["Time"].astype(str)
            ),
            "minutes": pd.to_numeric(frame["Min Delay"]),
        }
    )
    if incidents.isna().any().any():
        raise ValueError("Line, date, time and delay must not be missing")
    incidents = incidents[incidents["line"].isin(LINES)].copy()
    incidents["hour_start"] = incidents["start"].dt.floor("h")
    return incidents


def _carryover_hours(delays):
    """List later hours that begin while an earlier delay is still running."""
    end = delays["start"] + pd.to_timedelta(delays["minutes"], unit="m")
    rows = [
        (line, hour)
        for line, first, last in zip(delays["line"], delays["hour_start"], end)
        for hour in pd.date_range(first, last, freq="h", inclusive="neither")
    ]
    return pd.MultiIndex.from_tuples(rows, names=KEYS)


def build_line_hours(frame, threshold=DELAY_THRESHOLD_MINUTES):
    incidents = _load_incidents(frame)
    if incidents.empty:
        raise ValueError("No subway incidents are available")
    delays = incidents[incidents["minutes"].ge(threshold)]

    first_day = incidents["start"].min().normalize()
    last_hour = incidents["start"].max().normalize() + pd.Timedelta(hours=23)
    hours = pd.date_range(first_day, last_hour, freq="h")
    table = pd.MultiIndex.from_product([LINES, hours], names=KEYS).to_frame(index=False)
    table = table[is_operating_hour(table["hour_start"])]

    summary = incidents.groupby(KEYS).agg(incident_records=("minutes", "size"))
    delay_summary = delays.groupby(KEYS).agg(
        delay_count=("minutes", "size"),
        longest_delay_minutes=("minutes", "max"),
        total_delay_minutes=("minutes", "sum"),
    )
    table = table.merge(summary, on=KEYS, how="left").merge(
        delay_summary, on=KEYS, how="left"
    )
    counts = [*summary.columns, *delay_summary.columns]
    table[counts] = table[counts].fillna(0).astype(int)

    table["delayed"] = table["delay_count"].gt(0).astype(int)
    if len(delays):
        table["carryover"] = pd.MultiIndex.from_frame(table[KEYS]).isin(
            _carryover_hours(delays)
        )
    else:
        table["carryover"] = False
    days_with_records = pd.MultiIndex.from_arrays(
        [incidents["line"], incidents["start"].dt.normalize()]
    )
    table["line_day_has_records"] = pd.MultiIndex.from_arrays(
        [table["line"], table["hour_start"].dt.normalize()]
    ).isin(days_with_records)

    table["hour"] = table["hour_start"].dt.hour
    table["weekday"] = table["hour_start"].dt.day_name()
    table["month"] = table["hour_start"].dt.month
    return table.sort_values(["hour_start", "line"]).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(
        description="Build the line-hour table used for delay-probability modeling."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/ttc-subway-2024-2026.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/modeling/line_hours.csv"),
    )
    args = parser.parse_args()

    frame = pd.read_csv(args.input)
    table = build_line_hours(frame)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)

    # Describe only the pre-2026 rows, so the held-out year stays unseen.
    seen = table[table["hour_start"].lt("2026-01-01")]
    print(f"Rows: {len(table)} ({len(seen)} before 2026)")
    print("Before 2026, by line:")
    print(
        seen.groupby("line")
        .agg(
            line_hours=("delayed", "size"),
            delayed_rate=("delayed", "mean"),
            no_delay_but_carryover=(
                "carryover",
                lambda flag: (flag & seen.loc[flag.index, "delayed"].eq(0)).sum(),
            ),
            hours_on_days_without_records=(
                "line_day_has_records",
                lambda flag: (~flag).sum(),
            ),
        )
        .round(3)
        .to_string()
    )
    incidents = _load_incidents(frame)
    delays = incidents[
        incidents["minutes"].ge(DELAY_THRESHOLD_MINUTES)
        & incidents["start"].lt("2026-01-01")
    ]
    outside = (~is_operating_hour(delays["start"])).sum()
    print(f"Delays outside operating hours, left out: {outside} of {len(delays)}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()

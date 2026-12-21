"""Download hourly Toronto weather and turn it into model features."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
import argparse
import json

import numpy as np
import pandas as pd


# Environment and Climate Change Canada's public API, station "TORONTO CITY".
API_URL = "https://api.weather.gc.ca/collections/climate-hourly/items?"
CLIMATE_ID = "6158355"
SOURCE_COLUMNS = {
    "STATION_NAME": "station_name",
    "LOCAL_DATE": "time_standard",
    "TEMP": "temperature",
    "PRECIP_AMOUNT": "precipitation",
}
WEATHER_FEATURES = ["degrees_below_zero", "degrees_above_25", "rain_3h", "snow_12h"]


def download_month(period):
    query = {
        "f": "json",
        "CLIMATE_IDENTIFIER": CLIMATE_ID,
        "LOCAL_YEAR": period.year,
        "LOCAL_MONTH": period.month,
        "limit": 800,  # A month has at most 744 hours.
    }
    with urlopen(API_URL + urlencode(query), timeout=60) as response:
        records = [item["properties"] for item in json.load(response)["features"]]
    return pd.DataFrame(records)[list(SOURCE_COLUMNS)].rename(columns=SOURCE_COLUMNS)


def fill_missing_hours(weather, periods):
    """Return one row per hour; hours the API left out become blank rows."""
    weather = weather.assign(time_standard=pd.to_datetime(weather["time_standard"]))
    if weather["time_standard"].duplicated().any():
        raise ValueError("Weather contains repeated hours")
    expected = pd.date_range(
        periods[0].start_time, periods[-1].end_time.floor("h"), freq="h"
    )
    if not weather["time_standard"].isin(expected).all():
        raise ValueError("Weather contains hours outside the requested months")
    return (
        weather.set_index("time_standard")
        .reindex(expected)
        .rename_axis("time_standard")
        .reset_index()
    )


def to_local_time(time_standard):
    """Convert year-round standard time to Toronto clock time, as the TTC uses."""
    standard = pd.to_datetime(time_standard).dt.tz_localize("Etc/GMT+5")
    return standard.dt.tz_convert("America/Toronto").dt.tz_localize(None)


def build_weather_features(weather):
    data = weather.copy()
    data["hour_start"] = to_local_time(data["time_standard"])
    data = data.sort_values("time_standard").reset_index(drop=True)
    # Fill short gaps with the last known value; longer gaps stay missing.
    temperature = data["temperature"].ffill(limit=3)
    precipitation = data["precipitation"]

    data["degrees_below_zero"] = (-temperature).clip(lower=0)
    data["degrees_above_25"] = (temperature - 25).clip(lower=0)
    # The station reports total precipitation only, so snow is approximated as
    # precipitation at or below 0 degrees.
    freezing = temperature.le(0)
    rain = precipitation.where(~freezing, 0)
    snow = precipitation.where(freezing, 0)
    data["rain_3h"] = np.log1p(rain.rolling(3, min_periods=1).sum())
    data["snow_12h"] = np.log1p(snow.rolling(12, min_periods=1).sum())
    # When clocks go back, 1:00 occurs twice; keep the first.
    data = data.drop_duplicates("hour_start")
    return data[["hour_start", *WEATHER_FEATURES]]


def add_weather(line_hours, features):
    """Join recorded weather for the same hour, and for 24 hours earlier."""
    earlier = features.rename(columns={name: f"{name}_lag24" for name in WEATHER_FEATURES})
    earlier = earlier.assign(hour_start=earlier["hour_start"] + pd.Timedelta(hours=24))
    return line_hours.merge(
        features, on="hour_start", how="left", validate="many_to_one"
    ).merge(earlier, on="hour_start", how="left", validate="many_to_one")


def main():
    parser = argparse.ArgumentParser(description="Download hourly Toronto weather.")
    parser.add_argument("--start", default="2023-12")
    parser.add_argument("--end", default="2026-11")
    parser.add_argument(
        "--output", type=Path, default=Path("data/raw/toronto-city-hourly-weather.csv")
    )
    args = parser.parse_args()

    periods = pd.period_range(args.start, args.end, freq="M")
    with ThreadPoolExecutor(max_workers=4) as pool:
        weather = pd.concat(pool.map(download_month, periods), ignore_index=True)

    if weather["station_name"].nunique() != 1:
        raise ValueError(f"Mixed stations: {weather['station_name'].unique()}")
    weather = fill_missing_hours(weather, periods)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    weather.to_csv(args.output, index=False)
    print(f"Station: {weather['station_name'].dropna().iloc[0]}, {len(weather)} hours")
    print(f"Missing values:\n{weather.isna().sum().to_string()}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()

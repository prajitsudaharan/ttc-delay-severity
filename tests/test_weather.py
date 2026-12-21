import numpy as np
import pandas as pd
import pytest

from src.ttc_delay.weather import (
    add_weather,
    build_weather_features,
    fill_missing_hours,
    to_local_time,
)


def make_weather(start, temperatures, precipitation):
    return pd.DataFrame(
        {
            "time_standard": pd.date_range(start, periods=len(temperatures), freq="h"),
            "temperature": temperatures,
            "precipitation": precipitation,
        }
    )


def test_standard_time_shifts_only_in_summer():
    local = to_local_time(pd.Series(["2025-01-15 08:00", "2025-07-15 08:00"]))
    assert local.tolist() == [
        pd.Timestamp("2025-01-15 08:00"),
        pd.Timestamp("2025-07-15 09:00"),
    ]


def test_precipitation_is_split_by_temperature_without_using_later_hours():
    weather = make_weather("2025-01-01", [5, 5, -2, -2], [1, 0, 3, 9])
    features = build_weather_features(weather)
    assert np.expm1(features["rain_3h"]).tolist() == pytest.approx([1, 1, 1, 0])
    assert np.expm1(features["snow_12h"]).tolist() == pytest.approx([0, 0, 3, 12])
    assert features["degrees_below_zero"].tolist() == [0, 0, 2, 2]


def test_repeated_autumn_hour_is_kept_once():
    weather = make_weather("2025-11-02 00:00", [5] * 6, [0] * 6)
    assert build_weather_features(weather)["hour_start"].is_unique


def test_lagged_weather_comes_from_the_day_before():
    weather = make_weather("2025-01-01", [-float(i) for i in range(48)], [0] * 48)
    hours = pd.DataFrame({"hour_start": [pd.Timestamp("2025-01-02 06:00")]})
    row = add_weather(hours, build_weather_features(weather)).iloc[0]
    assert row["degrees_below_zero"] == 30
    assert row["degrees_below_zero_lag24"] == 6


def test_hours_left_out_by_the_api_become_blank_rows():
    periods = pd.period_range("2025-01", "2025-01", freq="M")
    weather = make_weather("2025-01-01", [1.0] * 744, [0.0] * 744).drop(index=[5])
    filled = fill_missing_hours(weather, periods)
    assert len(filled) == 744
    assert filled["temperature"].isna().sum() == 1
    with pytest.raises(ValueError, match="repeated"):
        fill_missing_hours(pd.concat([weather, weather]), periods)

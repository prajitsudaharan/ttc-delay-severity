"""Test whether weather improves predictions of delay probability.

Uses Lines 1 and 2 before 2026. Each quarter of 2025 is predicted by models
fitted only on earlier data.
"""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.ttc_delay.weather import WEATHER_FEATURES, add_weather, build_weather_features


HOLDOUT_START = pd.Timestamp("2026-01-01")
FOLD_STARTS = pd.to_datetime(["2025-01-01", "2025-04-01", "2025-07-01", "2025-10-01"])
MODEL_LINES = ["YU", "BD"]
FEATURE_SETS = {
    "calendar": [],
    "calendar_plus_weather_24h_earlier": [f"{n}_lag24" for n in WEATHER_FEATURES],
    "calendar_plus_recorded_weather": WEATHER_FEATURES,
}


def calendar_matrix(table):
    """Line-by-hour, line-by-weekend and month indicators."""
    service_day = (table["hour_start"] - pd.Timedelta(hours=5)).dt.day_of_week
    weekend = np.where(service_day.ge(5), "weekend", "weekday")
    keys = pd.DataFrame(
        {
            "line_hour": table["line"] + "_" + table["hour"].astype(str),
            "line_day": table["line"] + "_" + weekend,
            "month": table["month"].astype(str),
        },
        index=table.index,
    )
    return pd.get_dummies(keys, dtype=float)


def forward_predictions(table):
    """Predict each fold from earlier rows; return the predicted rows."""
    calendar = calendar_matrix(table)
    ends = [*FOLD_STARTS[1:], HOLDOUT_START]
    folds = []
    for start, end in zip(FOLD_STARTS, ends):
        fit = table["hour_start"].lt(start)
        score = table["hour_start"].ge(start) & table["hour_start"].lt(end)
        fold = table.loc[score, ["hour_start", "line", "delayed"]].copy()
        fold["historical_line_rate"] = fold["line"].map(
            table[fit].groupby("line")["delayed"].mean()
        )
        for name, columns in FEATURE_SETS.items():
            matrix = pd.concat([calendar, table[columns]], axis=1)
            model = make_pipeline(
                StandardScaler(), LogisticRegression(C=0.1, max_iter=1000)
            )
            model.fit(matrix[fit], table.loc[fit, "delayed"])
            fold[name] = model.predict_proba(matrix[score])[:, 1]
        folds.append(fold)
    return pd.concat(folds, ignore_index=True)


def brier_gain_interval(
    predictions,
    name,
    reference,
    outcome="delayed",
    time="hour_start",
    draws=2000,
    seed=0,
):
    """95% interval for the relative Brier improvement, resampling whole days."""
    actual = predictions[outcome]
    errors = pd.DataFrame(
        {
            "reference": (predictions[reference] - actual) ** 2,
            "model": (predictions[name] - actual) ** 2,
        }
    )
    daily = errors.groupby(predictions[time].dt.date).sum().to_numpy()
    picks = np.random.default_rng(seed).integers(len(daily), size=(draws, len(daily)))
    totals = daily[picks].sum(axis=1)
    return np.percentile(1 - totals[:, 1] / totals[:, 0], [2.5, 97.5])


def summarize(predictions):
    actual = predictions["delayed"]
    rows = []
    for name in ["historical_line_rate", *FEATURE_SETS]:
        low, high = brier_gain_interval(predictions, name, "calendar")
        line_1 = predictions["line"].eq("YU")
        rows.append(
            {
                "model": name,
                "brier": ((predictions[name] - actual) ** 2).mean(),
                "auc": roc_auc_score(actual, predictions[name]),
                "auc_line_1": roc_auc_score(actual[line_1], predictions.loc[line_1, name]),
                "mean_prediction": predictions[name].mean(),
                "actual_rate": actual.mean(),
                "brier_gain_vs_calendar_low": low,
                "brier_gain_vs_calendar_high": high,
            }
        )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Compare delay-probability models with and without weather."
    )
    folder = Path("data/processed/modeling")
    parser.add_argument("--line-hours", type=Path, default=folder / "line_hours.csv")
    parser.add_argument(
        "--weather", type=Path, default=Path("data/raw/toronto-city-hourly-weather.csv")
    )
    parser.add_argument("--output", type=Path, default=folder / "weather_comparison.csv")
    args = parser.parse_args()

    table = pd.read_csv(args.line_hours, parse_dates=["hour_start"])
    table = table[table["hour_start"].lt(HOLDOUT_START) & table["line"].isin(MODEL_LINES)]
    table = add_weather(table, build_weather_features(pd.read_csv(args.weather)))
    needed = WEATHER_FEATURES + FEATURE_SETS["calendar_plus_weather_24h_earlier"]
    complete = table[needed].notna().all(axis=1)
    print(f"Rows without usable weather, left out: {(~complete).sum()} of {len(table)}")
    predictions = forward_predictions(table[complete].reset_index(drop=True))
    results = summarize(predictions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)
    print(f"Predicted line-hours in 2025: {len(predictions)}")
    print(results.round(4).set_index("model").T.to_string())
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()

"""Compare duration models on a validation period inside the training data.

The 2026 test file is deliberately not read here.
"""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.ttc_delay.stations import OTHER, add_clean_station


VALIDATION_START_DATE = pd.Timestamp("2025-07-01")
EXTREME_DELAY_MINUTES = 60
NUMERIC_FEATURES = ["hour", "month"]
CATEGORICAL_FEATURES = [
    "weekday",
    "line",
    "station_clean",
    "location_type",
    "bound",
    "incident_code",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
MODEL_PARAMS = {
    "loss": "absolute_error",
    "learning_rate": 0.05,
    "max_iter": 300,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 30,
    "l2_regularization": 1.0,
    "early_stopping": False,
    "random_state": 0,
}


def split_validation(train, validation_start=VALIDATION_START_DATE):
    dates = pd.to_datetime(train["event_date"])
    start = pd.Timestamp(validation_start)
    fit = train.loc[dates.lt(start)].reset_index(drop=True)
    validation = train.loc[dates.ge(start)].reset_index(drop=True)
    if fit.empty or validation.empty:
        raise ValueError(f"No records on one side of {start.date()}")
    return fit, validation


def predict_code_median(fit, validation):
    medians = fit.groupby("incident_code")["delay_minutes"].median()
    return (
        validation["incident_code"]
        .map(medians)
        .fillna(fit["delay_minutes"].median())
        .to_numpy(dtype=float)
    )


def _design_matrix(frame, features, categories):
    matrix = frame[features].copy()
    for column in features:
        if column in categories:
            # Values not seen while fitting become missing, which the model accepts.
            known = matrix[column].where(matrix[column].isin(categories[column]))
            matrix[column] = pd.Categorical(known, categories=categories[column])
    return matrix


def predict_boosting(fit, validation, features=FEATURES):
    categories = {
        column: sorted(fit[column].dropna().unique())
        for column in features
        if column in CATEGORICAL_FEATURES
    }
    model = HistGradientBoostingRegressor(
        categorical_features="from_dtype", **MODEL_PARAMS
    )
    model.fit(_design_matrix(fit, features, categories), fit["delay_minutes"])
    return model.predict(_design_matrix(validation, features, categories))


def score(actual, prediction):
    actual = np.asarray(actual, dtype=float)
    error = np.abs(actual - prediction)
    typical = actual < EXTREME_DELAY_MINUTES
    return {
        "mae_minutes": error.mean(),
        "mae_under_60_minutes": error[typical].mean(),
        "rmse_minutes": np.sqrt((error**2).mean()),
        "median_absolute_error_minutes": np.median(error),
    }


def mae_gain_interval(validation, reference, prediction, draws=2000, seed=0):
    """95% interval for the MAE reduction, resampling whole days."""
    actual = validation["delay_minutes"].to_numpy(dtype=float)
    gain = np.abs(actual - reference) - np.abs(actual - prediction)
    daily = pd.Series(gain).groupby(validation["event_date"].to_numpy())
    totals, counts = daily.sum().to_numpy(), daily.size().to_numpy()
    picks = np.random.default_rng(seed).integers(
        len(totals), size=(draws, len(totals))
    )
    return np.percentile(totals[picks].sum(1) / counts[picks].sum(1), [2.5, 97.5])


def compare_models(train, validation_start=VALIDATION_START_DATE):
    fit, validation = split_validation(add_clean_station(train), validation_start)
    without_code = [name for name in FEATURES if name != "incident_code"]
    predictions = {
        "global_median": np.full(len(validation), fit["delay_minutes"].median()),
        "incident_code_median": predict_code_median(fit, validation),
        "boosting_without_code": predict_boosting(fit, validation, without_code),
        "boosting": predict_boosting(fit, validation),
    }
    reference = predictions["incident_code_median"]

    rows = []
    for name, prediction in predictions.items():
        low, high = mae_gain_interval(validation, reference, prediction)
        rows.append(
            {
                "model": name,
                "fit_records": len(fit),
                "validation_records": len(validation),
                **score(validation["delay_minutes"], prediction),
                "mae_gain_vs_code_median_low": low,
                "mae_gain_vs_code_median_high": high,
            }
        )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Compare delay-duration models on a pre-2026 validation period."
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=Path("data/processed/modeling/duration_train.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/modeling/validation_metrics.csv"),
    )
    args = parser.parse_args()

    train = pd.read_csv(args.train)
    cleaned = add_clean_station(train)
    results = compare_models(train)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)

    print(
        f"Station labels: {train['station'].nunique()} raw, "
        f"{cleaned['station_clean'].nunique()} clean; "
        f"{cleaned['station_clean'].eq(OTHER).sum()} records unmatched"
    )
    print(results.round(3).T.to_string(header=False))
    print(f"Metrics written to: {args.output}")


if __name__ == "__main__":
    main()

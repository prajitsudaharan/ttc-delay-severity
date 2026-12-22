"""Estimate the chance that a delay of 5+ minutes reaches 15 minutes.

Each quarter of 2025 is predicted from earlier data only. 2026 is not used.
"""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.ttc_delay.cause_groups import (
    CAUSE_GROUPS_PATH,
    DELAY_MINUTES,
    SEVERE_MINUTES,
    add_cause_group,
)
from src.ttc_delay.delay_probability import (
    FOLD_STARTS,
    HOLDOUT_START,
    brier_gain_interval,
)
from src.ttc_delay.stations import add_clean_station


# A code with this many delays is weighted equally with its group.
SHRINKAGE = 20
CONTEXT = ["line", "hour", "weekday", "month", "station_clean", "location_type"]
MODELS = ["overall_rate", "cause_group", "incident_code", "code_time_and_place"]


def prepare_delays(incidents, groups):
    data = incidents[incidents["Min Delay"].ge(DELAY_MINUTES)]
    data = add_cause_group(data, groups)
    delays = pd.DataFrame(
        {
            "date": pd.to_datetime(data["Date"]),
            "severe": data["Min Delay"].ge(SEVERE_MINUTES).astype(int),
            "code": data["Code"].str.strip().str.upper(),
            "cause_group": data["cause_group"],
            "line": data["canonical_line"],
            "station": data["Station"],
            "hour": data["Time"].str[:2].astype(int),
        }
    )
    delays["weekday"] = delays["date"].dt.day_name()
    delays["month"] = delays["date"].dt.month
    return add_clean_station(delays).reset_index(drop=True)


def shrunk_rates(fit, column, fallback):
    """Severe rate per category, pulled toward a fallback when data is scarce."""
    counts = fit.groupby(column)["severe"].agg(["sum", "size"])
    prior = fallback.reindex(counts.index) if isinstance(fallback, pd.Series) else fallback
    return (counts["sum"] + SHRINKAGE * prior) / (counts["size"] + SHRINKAGE)


def predict_from_causes(fit, new):
    """Return overall, group and code predictions; unseen codes use their group."""
    overall = fit["severe"].mean()
    group_rates = shrunk_rates(fit, "cause_group", overall)
    group_of_code = fit.drop_duplicates("code").set_index("code")["cause_group"]
    code_rates = shrunk_rates(fit, "code", group_of_code.map(group_rates))
    by_group = new["cause_group"].map(group_rates).fillna(overall)
    return pd.DataFrame(
        {
            "overall_rate": overall,
            "cause_group": by_group,
            "incident_code": new["code"].map(code_rates).fillna(by_group),
        },
        index=new.index,
    )


def severity_by_code(delays):
    """List every incident code with its delays, severe delays and rates."""
    table = delays.groupby("code").agg(
        cause_group=("cause_group", "first"),
        delays=("severe", "size"),
        severe=("severe", "sum"),
    )
    rates = predict_from_causes(delays, table.reset_index())
    table["estimate"] = rates["incident_code"].to_numpy()
    table["group_rate"] = rates["cause_group"].to_numpy()
    table["overall_rate"] = rates["overall_rate"].to_numpy()
    return table


def combine_rare_codes(table, minimum):
    """Pool codes with few delays into one row, for display only.

    The pooled estimate is the average of the codes' own estimates, weighted by
    their delays, so the model itself is unchanged.
    """
    common = table[table["delays"].ge(minimum)]
    rare = table[table["delays"].lt(minimum)]
    rows = common.sort_values("estimate", ascending=False)[
        ["description", "delays", "severe", "estimate"]
    ]
    if rare.empty:
        return rows.reset_index(drop=True)
    pooled = pd.DataFrame(
        {
            "description": [f"Less common types ({len(rare)})"],
            "delays": [rare["delays"].sum()],
            "severe": [rare["severe"].sum()],
            "estimate": [np.average(rare["estimate"], weights=rare["delays"])],
        }
    )
    return pd.concat([rows, pooled], ignore_index=True)


def predict_with_context(fit, new):
    columns = ["cause_group", "code", *CONTEXT]
    fit_matrix = pd.get_dummies(fit[columns].astype(str), dtype=float)
    new_matrix = pd.get_dummies(new[columns].astype(str), dtype=float)
    new_matrix = new_matrix.reindex(columns=fit_matrix.columns, fill_value=0)
    model = LogisticRegression(C=0.3, max_iter=2000).fit(fit_matrix, fit["severe"])
    return model.predict_proba(new_matrix)[:, 1]


def forward_predictions(delays):
    folds = []
    for start, end in zip(FOLD_STARTS, [*FOLD_STARTS[1:], HOLDOUT_START]):
        fit = delays[delays["date"].lt(start)]
        new = delays[delays["date"].ge(start) & delays["date"].lt(end)]
        rates = predict_from_causes(fit, new)
        fold = new.join(rates.rename(columns={"cause_group": "cause_group_prediction"}))
        fold["code_time_and_place"] = predict_with_context(fit, new)
        folds.append(fold)
    return pd.concat(folds, ignore_index=True)


def summarize(predictions):
    actual = predictions["severe"]
    rows = []
    for name in MODELS:
        column = "cause_group_prediction" if name == "cause_group" else name
        low, high = brier_gain_interval(
            predictions, column, "cause_group_prediction", "severe", "date"
        )
        rows.append(
            {
                "model": name,
                "brier": ((predictions[column] - actual) ** 2).mean(),
                "auc": roc_auc_score(actual, predictions[column]),
                "brier_gain_vs_group_low": low,
                "brier_gain_vs_group_high": high,
            }
        )
    return pd.DataFrame(rows)


def calibration(predictions, column="incident_code"):
    """Compare predicted and actual severe rates in bands of predicted risk."""
    bands = pd.cut(predictions[column], [0, 0.05, 0.1, 0.2, 0.3, 1], include_lowest=True)
    return predictions.groupby(bands, observed=True).agg(
        delays=("severe", "size"), predicted=(column, "mean"), actual=("severe", "mean")
    )


def main():
    parser = argparse.ArgumentParser(description="Compare delay-severity models.")
    folder = Path("data/processed")
    parser.add_argument(
        "--incidents", type=Path, default=folder / "ttc-subway-2024-2026.csv"
    )
    parser.add_argument("--cause-groups", type=Path, default=CAUSE_GROUPS_PATH)
    parser.add_argument("--output-dir", type=Path, default=folder / "modeling")
    args = parser.parse_args()

    incidents = pd.read_csv(args.incidents)
    incidents = incidents[pd.to_datetime(incidents["Date"]).lt(HOLDOUT_START)]
    groups = pd.read_csv(args.cause_groups, keep_default_na=False)
    predictions = forward_predictions(prepare_delays(incidents, groups))
    results = summarize(predictions)
    table = calibration(predictions)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output_dir / "severity_comparison.csv", index=False)
    table.to_csv(args.output_dir / "severity_calibration.csv")
    print(f"Predicted delays in 2025: {len(predictions)}")
    print(results.round(4).to_string(index=False))
    print("\nCalibration of the incident-code model:")
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()

"""Run the one-time 2026 test of the severity model.

Rules, fixed before any 2026 result was seen:

- The model is the incident-code model from severity_model.py, fitted on all
  2024-2025 delays of 5+ minutes. Nothing is changed after seeing the result.
- It is compared with the overall rate and the cause-group rates.
- The main result uses every 2026 delay. SUL, a code that first appears in 2026
  and is not in the TTC codebook, is its own category and is predicted with the
  overall rate. Results without SUL are reported as a secondary check.
- The result is reported whatever it shows.
"""

from pathlib import Path
import argparse

import pandas as pd
from sklearn.metrics import roc_auc_score

from src.ttc_delay.cause_groups import CAUSE_GROUPS_PATH
from src.ttc_delay.delay_probability import HOLDOUT_START, brier_gain_interval
from src.ttc_delay.severity_model import (
    calibration,
    predict_from_causes,
    prepare_delays,
)


NEW_CODE = "SUL"
MODELS = ["overall_rate", "group_rate", "incident_code"]


def predict_test_period(delays, test_start=HOLDOUT_START):
    fit = delays[delays["date"].lt(test_start)]
    test = delays[delays["date"].ge(test_start)]
    if fit.empty or test.empty:
        raise ValueError("Both a training and a test period are needed")
    rates = predict_from_causes(fit, test).rename(columns={"cause_group": "group_rate"})
    return test.join(rates).reset_index(drop=True)


def score_models(predictions):
    actual = predictions["severe"]
    rows = []
    for name in MODELS:
        row = {
            "model": name,
            "delays": len(predictions),
            "actual_rate": actual.mean(),
            "mean_prediction": predictions[name].mean(),
            "brier": ((predictions[name] - actual) ** 2).mean(),
            "auc": roc_auc_score(actual, predictions[name]),
        }
        for reference in ("overall_rate", "group_rate"):
            low, high = brier_gain_interval(
                predictions, name, reference, outcome="severe", time="date"
            )
            row[f"gain_vs_{reference}_low"] = low
            row[f"gain_vs_{reference}_high"] = high
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate(delays, test_start=HOLDOUT_START):
    predictions = predict_test_period(delays, test_start)
    subsets = {
        "all_delays": predictions,
        f"without_{NEW_CODE}": predictions[predictions["code"].ne(NEW_CODE)],
    }
    results = pd.concat(
        [score_models(part).assign(subset=name) for name, part in subsets.items()],
        ignore_index=True,
    )
    return results, calibration(predictions)


def main():
    parser = argparse.ArgumentParser(description="Run the one-time 2026 test.")
    parser.add_argument(
        "--incidents", type=Path, default=Path("data/processed/ttc-subway-2024-2026.csv")
    )
    parser.add_argument("--cause-groups", type=Path, default=CAUSE_GROUPS_PATH)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/final_test"))
    args = parser.parse_args()

    results_path = args.output_dir / "results.csv"
    if results_path.exists():
        raise SystemExit(f"The test has already been run: see {results_path}")

    groups = pd.read_csv(args.cause_groups, keep_default_na=False)
    delays = prepare_delays(pd.read_csv(args.incidents), groups)
    results, bands = evaluate(delays)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(results_path, index=False)
    bands.to_csv(args.output_dir / "calibration.csv")
    print(results.round(4).set_index(["subset", "model"]).T.to_string())
    print("\nCalibration of the incident-code model:")
    print(bands.round(3).to_string())


if __name__ == "__main__":
    main()

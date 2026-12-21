from pathlib import Path
import argparse

import pandas as pd


def _positive_delay_target(frame, name):
    if "delay_minutes" not in frame:
        raise ValueError(f"{name} data is missing delay_minutes")
    target = pd.to_numeric(frame["delay_minutes"], errors="coerce")
    if target.empty:
        raise ValueError(f"{name} data is empty")
    if target.isna().any() or target.le(0).any():
        raise ValueError(f"{name} delay_minutes must contain only positive values")
    return target


def evaluate_median_baseline(train, test):
    train_target = _positive_delay_target(train, "Training")
    test_target = _positive_delay_target(test, "Test")
    prediction = train_target.median()
    absolute_error = (test_target - prediction).abs()

    return {
        "baseline": "training_median",
        "train_records": len(train_target),
        "test_records": len(test_target),
        "prediction_minutes": prediction,
        "test_actual_median_minutes": test_target.median(),
        "mae_minutes": absolute_error.mean(),
        "rmse_minutes": (absolute_error.pow(2).mean()) ** 0.5,
        "median_absolute_error_minutes": absolute_error.median(),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a training-median delay-duration baseline."
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=Path("data/processed/modeling/duration_train.csv"),
    )
    parser.add_argument(
        "--test",
        type=Path,
        default=Path("data/processed/modeling/duration_test.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/modeling/median_baseline_metrics.csv"),
    )
    args = parser.parse_args()

    metrics = evaluate_median_baseline(
        pd.read_csv(args.train),
        pd.read_csv(args.test),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([metrics]).to_csv(args.output, index=False)

    for name, value in metrics.items():
        if name.endswith("_minutes"):
            print(f"{name}: {value:.2f}")
        else:
            print(f"{name}: {value}")
    print(f"Metrics written to: {args.output}")


if __name__ == "__main__":
    main()

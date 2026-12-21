import pytest
import pandas as pd

from src.ttc_delay.median_baseline import evaluate_median_baseline


def test_evaluate_median_baseline_scores_held_out_delays():
    train = pd.DataFrame({"delay_minutes": [2, 4, 6]})
    test = pd.DataFrame({"delay_minutes": [1, 5, 10]})

    metrics = evaluate_median_baseline(train, test)

    assert metrics["prediction_minutes"] == 4
    assert metrics["mae_minutes"] == pytest.approx(10 / 3)
    assert metrics["rmse_minutes"] == pytest.approx((46 / 3) ** 0.5)
    assert metrics["median_absolute_error_minutes"] == 3


def test_evaluate_median_baseline_rejects_zero_delay_targets():
    train = pd.DataFrame({"delay_minutes": [2, 4]})
    test = pd.DataFrame({"delay_minutes": [0, 5]})

    with pytest.raises(ValueError, match="only positive values"):
        evaluate_median_baseline(train, test)

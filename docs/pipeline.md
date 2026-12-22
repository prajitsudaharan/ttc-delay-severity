# Pipeline reference

Every step in detail: what it reads, what it writes, and the assumptions behind it. For a plain-language overview, see [how-it-works.md](how-it-works.md).

Run all commands from the repository root.

## Raw data

Source files are stored in `data/raw/`:

- The 2024 workbook and exact CSV export
- TTC subway delay data covering 2025–2026
- TTC subway delay README and subway delay-code workbook

Do not modify files in `data/raw/`. The CSV is for reproducible analysis; the XLSX is retained as the source record.

## Build the pooled dataset

```bash
python src/ttc_delay/load_data.py \
  data/raw/ttc-subway-delay-data-2024.csv \
  'data/raw/TTC Subway Delay Data since 2025.csv' \
  --output data/processed/ttc-subway-2024-2026.csv
```

The default pipeline retains identifiable YU, BD, and SHP subway records and excludes multi-line or unrecognized line labels. It does not infer valid non-delay observations, remove duplicate candidates, or add weather data.

## Initial exploratory summaries

After building the pooled dataset, create descriptive CSV tables with:

```bash
python -m src.ttc_delay.explore_data
```

The tables summarize records by year, month, weekday, hour, line, and delay code, alongside missing-value and data-quality checks. Delay medians and percentiles are calculated only among records with `Min Delay` greater than zero. The `by_code.csv` table adds descriptions from the subway section of the TTC codebook; unmatched codes remain in the table with a blank description. The `duplicate_candidates.csv` table exposes rows with matching values across the shared incident fields for review. These are candidates, not confirmed duplicate incidents: some 2025–2026 candidate rows have distinct source IDs, and no records are removed. A zero-minute incident remains an incident record; these summaries do not treat it as a no-incident observation.

## Prepare a duration-modeling cohort

After creating the pooled dataset, prepare positive-delay incidents for an out-of-time evaluation:

```bash
python -m src.ttc_delay.prepare_duration_data
```

This writes `duration_train.csv` (events before 2026) and `duration_test.csv` (events from 2026 onward) under `data/processed/modeling/`. The target is `delay_minutes`; zero-minute records are excluded because they are incidents without a positive recorded service delay, not known no-incident examples. The output retains duplicate-candidate rows and incident codes absent from the codebook. Candidate features are `hour`, `weekday`, `month`, `line`, `station`, `incident_code`, and `bound`; `event_date` is retained for split/audit purposes, and `duplicate_candidate` is an audit flag, not a model feature. `Min Gap`, vehicle identifiers, and source IDs are excluded to avoid target leakage or identifier memorization. Incident code is only suitable for a conditional duration estimate after the incident has been coded, not for predicting incidents before they occur. The 2026 test period currently ends in November, so it is a held-out historical period rather than a complete-year forecast.

## Median baseline

Evaluate a simple benchmark that predicts the training-set median delay for every held-out incident:

```bash
python -m src.ttc_delay.median_baseline
```

This writes MAE, RMSE, and median absolute error in minutes to `data/processed/modeling/median_baseline_metrics.csv`. MAE is the primary comparison metric; RMSE is also reported because it gives larger errors more weight and will be sensitive to extreme delays. The benchmark ignores incident features and is a reference point, not a predictive model.

## Compare duration models

Compare a boosted-tree model with simple baselines on a validation period inside the training data:

```bash
python -m src.ttc_delay.train_duration_model
```

Models are fitted on events before July 2025 and scored on July to December 2025. The script never reads the 2026 test file, which is reserved for one final evaluation. Results go to `data/processed/modeling/validation_metrics.csv`:

| Model | MAE (minutes) | MAE, delays under 60 minutes |
|---|---|---|
| Overall median | 3.90 | 3.17 |
| Median by incident code | 3.69 | 3.10 |
| Boosted trees without incident code | 3.86 | 3.14 |
| Boosted trees | 3.58 | 2.93 |

The gain columns give a 95% interval for the MAE reduction relative to the incident-code median, resampling whole days. Extreme delays are not predicted well by any of these models.

Station labels are cleaned by explicit rules in `src/ttc_delay/stations.py`; the raw label is kept. Renamed stations share one name (Dundas/TMU, Eglinton West/Cedarvale), and segments such as "UNION TO KING" are assigned to the first station named.

## Build the line-hour table

The source lists incidents only, so it has no record of normal service. To model the probability of a delay, build one row per line per operating hour:

```bash
python -m src.ttc_delay.build_line_hours
```

This writes `data/processed/modeling/line_hours.csv`. `delayed` is 1 when at least one delay of 5 minutes or more was recorded as starting on that line in that hour. A zero-minute record is a logged incident, not evidence of normal service, so it does not decide the label.

Assumptions and limits:

- An hour without a recorded delay is treated as "no delay". This relies on the TTC logging delays consistently.
- Operating hours are approximate: 5:00 to 1:59 from Monday to Saturday; on Sunday, 0:00 to 1:59 and from 8:00. Later holiday openings and planned closures are not handled.
- `carryover` marks hours that begin while an earlier delay is still running, so they are not mistaken for normal service.
- `line_day_has_records` is false when a line has no records all day, which may mean a quiet day or missing data. It is an audit flag.
- `incident_records`, the delay counts and minutes, and `line_day_has_records` are only known afterwards, so they must not be used as features for the same hour.

## Exploratory charts

After building the line-hour table, draw the charts in `reports/figures/`:

```bash
python -m src.ttc_delay.plot_delays
```

They use 2024 and 2025 only, so the 2026 test period stays unseen.

![Share of hours with a new delay, by hour and line](../reports/figures/delay_rate_by_hour.png)

![Share of hours with a new delay, by month and line](../reports/figures/delay_rate_by_month.png)

![Share of delay minutes by recorded cause](../reports/figures/delay_minutes_by_cause.png)

![Frequency and severity of delays by cause group](../reports/figures/severity_by_cause_group.png)

Cause groups come from `data/reference/cause_groups.csv`, which assigns every incident code to one of nine groups. The grouping is a judgment made for this project, not a TTC classification.

These charts describe when delays were recorded and how they were coded. They do not show what caused them, and two years are too few to establish a seasonal pattern.

## Does weather improve delay-probability predictions?

```bash
python -m src.ttc_delay.weather            # download hourly weather
python -m src.ttc_delay.delay_probability  # compare models
```

Weather comes from Environment and Climate Change Canada's public API (station TORONTO CITY). Timestamps are converted from year-round standard time to Toronto clock time. The station does not report snowfall, so precipitation at or below 0 °C stands in for snow.

Logistic regressions for Lines 1 and 2 predict whether a delay of 5 minutes or more begins in each hour of 2025. Each quarter is predicted using earlier data only.

| Model | Brier score (lower is better) | AUC |
|---|---|---|
| Historical rate for the line | 0.1872 | 0.559 |
| Calendar (hour, weekend, month) | 0.1864 | 0.581 |
| Calendar + weather 24 hours earlier | 0.1865 | 0.579 |
| Calendar + recorded weather | 0.1864 | 0.581 |

Weather did not measurably improve these predictions. "Recorded weather" is what was measured in the same hour, which nobody knows a day ahead, so that row stands for a perfect forecast rather than achievable performance.

## Which delays become severe?

```bash
python -m src.ttc_delay.severity_model
```

This estimates the chance that a delay of 5 minutes or more reaches 15 minutes. Each quarter of 2025 is predicted using earlier data only (4,923 delays).

| Model | Brier score (lower is better) | AUC |
|---|---|---|
| Overall rate | 0.1429 | about 0.5 |
| Cause group (9 groups) | 0.1349 | 0.671 |
| Incident code | 0.1261 | 0.742 |
| Incident code + time and place | 0.1259 | 0.742 |

The incident-code model blends each code's rate with its group's rate, so rare codes rely mostly on the group. Its probabilities match what happened closely; see `severity_calibration.csv` in `data/processed/modeling/`.

Codes may be recorded or revised after an incident ends, so this describes how severity differs by cause. It is not evidence of live forecasting ability.

## Final test on 2026

The rules were committed before the test was run (`src/ttc_delay/final_test.py`), and the model was not changed afterwards. It was fitted on 2024 and 2025 and scored on 4,275 delays from January to November 2026.

| Model | Brier score (lower is better) | AUC |
|---|---|---|
| Overall rate | 0.1264 | 0.500 |
| Cause group | 0.1190 | 0.669 |
| Incident code | **0.1095** | **0.764** |

The incident-code model's Brier score was 13% lower than the overall rate's (95% interval 11% to 16%). It overestimated risk: it predicted 17.4% severe on average, and 14.8% were.

`SUL`, a code that first appears in 2026 without an official description, was kept as its own category. Leaving out its 33 delays barely changes the result. Full results are in `reports/final_test/`.

To protect the single-use test, the script stops if results already exist.

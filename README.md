# What makes a Toronto subway delay severe?

![Simplified map of Toronto subway Lines 1, 2 and 4](assets/logos/subway-map-wide.png)

Subway delays in Toronto are hard to predict from the time, line or weather. But once an incident happens, its cause says a lot about how serious the delay will be. Using TTC incident logs from 2024 and 2025, I built a model that estimates the chance of a delay reaching 15 minutes, then tested it once on 2026 data it had never seen.

![Frequency and severity of delays by cause group](reports/figures/severity_by_cause_group.png)

## Key findings

- **A few long delays do much of the damage.** Only 17% of delays of 5 minutes or more reach 15 minutes, but they account for 47% of the minutes lost.
- **Cause is the best predictor of severity.** About 42% of delays involving a person at track level become severe, against 7% for train equipment problems.
- **Weather didn't help predict when delays begin,** even using the weather actually recorded in that hour. Extreme cold and heavy snow may matter, but there were too few such days to tell.
- **The severity model held up on new data.** On 4,275 delays from 2026 it reached an AUC of 0.76, where 0.5 is guessing. It overestimated risk somewhat, predicting 17.4% severe when 14.8% were.

## How it was done

1. **Clean the data:** combine about 80,000 incident records, standardize station and line names, and check for errors. Utilize pandas and generic python rules when cleaning the data.
2. **Include the quiet hours:** the TTC only logs incidents, so I built a table of every operating hour to study when delays do *not* begin.
3. **Test forward in time:** each model learns from earlier dates and is scored on later ones.
4. **Keep simple baselines:** every model has to beat a simple guess.
5. **Hold back a final test:** I committed the test rules before running it on 2026 data, and did not change the model afterwards.

[How it works](docs/how-it-works.md) explains the decisions in plain language. The [pipeline reference](docs/pipeline.md) covers each step in detail.

## Limits

- The results show what is associated with severe delays, not what causes them.
- Incident codes may be recorded or changed after an incident ends, so this is not proof that the model could forecast severity live.
- The cause groups are my own, not an official TTC classification.
- Very long delays are rare, and the models predict their length poorly.

## Run it yourself

You need Python 3.10 or later (tested on 3.14). The source data is included.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[test]"
pytest
```

Then rebuild the results, in this order:

```bash
python -m src.ttc_delay.load_data data/raw/ttc-subway-delay-data-2024.csv "data/raw/TTC Subway Delay Data since 2025.csv"
python -m src.ttc_delay.build_line_hours
python -m src.ttc_delay.delay_probability
python -m src.ttc_delay.severity_model
python -m src.ttc_delay.plot_delays
```

The 2026 test has already been run, and its results are in [reports/final_test](reports/final_test/).

## Explore the results

A small Streamlit app shows how severe each type of incident tends to be, when delays begin, and how the model did on the 2026 test:

```bash
pip install -e ".[app]"
streamlit run app.py
```

It needs the tables from the `load_data` and `build_line_hours` steps above.

## Project layout

| Path | Contents |
|---|---|
| `app.py` | The interactive explorer |
| `src/ttc_delay/` | The code, one file per step |
| `tests/` | Automated tests |
| `data/raw/` | Original data files |
| `data/reference/` | The table that assigns each incident code to a cause group |
| `reports/` | Charts and final test results |
| `docs/` | Project guide and pipeline reference |

## Data sources

- [TTC Subway Delay Data](https://open.toronto.ca/dataset/ttc-subway-delay-data/), City of Toronto. Contains information licensed under the Open Government Licence – Toronto.
- Hourly weather for station Toronto City, from Environment and Climate Change Canada's [public API](https://api.weather.gc.ca/).

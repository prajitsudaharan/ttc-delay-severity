# How this project works

A plain-language guide to what the project does, why it was built this way, and what it has found. It is updated as the project grows.

_Last updated: December 21, 2026_

## In one minute

The TTC publishes a log of subway incidents. This project asks two questions:

1. **Can we predict when a delay will begin?** Barely. Line, hour, weekend and month give a weak signal, and weather adds nothing measurable.
2. **What makes a delay severe?** Mostly its cause. Fires, weather, debris and people at track level are uncommon, but over 40% of those delays last 15 minutes or more.

The second question is the main focus, because the data describes incidents directly and that is where the signal is.

## How the project changed, and why

**The original idea** was to predict subway delays from weather, time and location, in two stages: first the chance of a delay, then how long it would last.

| What we tried | What we found | What we did |
|---|---|---|
| Use zero-minute records as "no delay" examples | They are incidents too, not normal service | Built a table of every operating hour |
| Predict when delays begin from line, hour, weekend and month | Weak signal (AUC 0.58) | Kept it as a documented result |
| Add weather | No measurable improvement, even with the weather actually recorded | Reported that it didn't help |
| Predict which delays become severe | Time and place barely helped, but cause did (AUC about 0.75 in a first check) | Made severity and causes the main focus |
| Combine codes into groups | Easier to read, but less accurate | Used groups to explain and exact codes to predict |

**Simpler tools were enough.** The original plan mentioned XGBoost and SHAP, a method for explaining complex models. The final severity model is a table of rates by incident code, adjusted for rare codes. Adding time and place through a larger model didn't improve it, and a table can be read directly without a separate explanation method.

**In one sentence:** we tested the original idea, found that the evidence didn't support it, and followed what the data showed.

## How the data flows

```
TTC files + codebook                     Environment Canada weather
        |                                            |
   load_data.py                                 weather.py
        |                                            |
 one clean incident table                            |
        |                                            |
        +--> explore_data.py --> summary tables      |
        |                                            |
        +--> cause_groups.py --> severity_model.py --> final_test.py
        |                                            |
        +--> prepare_duration_data.py                |
        |        +--> median_baseline.py             |
        |        +--> stations.py --> train_duration_model.py
        |                                            |
        +--> build_line_hours.py --> delay_probability.py
                     |
              plot_delays.py --> charts
```

## What each file does

These are in `src/ttc_delay/`, except `app.py`, which is in the main folder.

| File | Job |
|---|---|
| `load_data.py` | Combines the yearly TTC files, checks them, and standardizes line names |
| `explore_data.py` | Makes summary tables by year, month, hour, line and code |
| `cause_groups.py` | Puts each incident code into one of nine groups and measures severity |
| `severity_model.py` | Estimates the chance that a delay reaches 15 minutes |
| `final_test.py` | Runs the one-time test on 2026 data |
| `stations.py` | Turns messy station text into consistent names |
| `prepare_duration_data.py` | Splits delays into training data (2024–2025) and test data (2026) |
| `median_baseline.py` | Scores the simplest possible guess: always the median |
| `train_duration_model.py` | Compares models that predict how many minutes a delay lasts |
| `build_line_hours.py` | Builds one row per line per operating hour, including quiet hours |
| `weather.py` | Downloads weather and turns it into features |
| `delay_probability.py` | Tests whether weather helps predict when delays begin |
| `plot_delays.py` | Draws the charts in `reports/figures/` |
| `app.py` | Interactive app: severity by incident type, delay patterns, and the 2026 test |

The commands to run each step are in the [pipeline reference](pipeline.md).

## Key decisions, and why

**A zero-minute record is not "no delay".** Every row exists because something went wrong. When service runs normally, nobody writes a row. So we built a table of every operating hour to include the quiet ones. This assumes the TTC logs delays consistently.

**A delay counts from 5 minutes, and is severe from 15.** Five is the median recorded delay. Delays of 15 minutes or more are only 17% of those, but account for 47% of the minutes lost.

**2026 was locked away for one final test.** Models were built and compared on 2024–2025, so we couldn't tune our way to a flattering score. The rules for the test were committed to git before it was run. One exception: the simple median baseline had already been scored on it, and early data checks looked at 2026 totals.

**We always test forward in time.** Models learn from earlier dates and are scored on later ones, as in real use.

**No information from the future.** Tomorrow's recorded weather doesn't exist yet when you predict, so using it is called *data leakage*. We tested it only to show the best case, and even that didn't help.

**Codes are grouped by what they say, not by what we guess happened.** For example, "Unsanitary Vehicle" goes under train condition, because the code records the state of the train and not who caused it. Passenger alarms with no trouble found have their own group, because they are almost never severe and would hide how serious medical incidents are.

**Rare codes borrow from their group.** Half of the 117 codes have fewer than 20 delays, too few for a reliable rate. Each code's rate is blended with its group's rate, and the fewer delays it has, the more it leans on the group. This is called *shrinkage*.

**An unidentified code stays unidentified.** `SUL` first appears in 2026 and isn't in the TTC codebook. We kept its delays but gave it its own category, instead of mixing it into "Other". The model had never seen it, so it used the overall average rate.

## What we have found so far

Figures are from 2024–2025 unless marked as the final test.

**When delays begin**
- A 5+ minute delay begins in 32% of operating hours on Line 1, 21% on Line 2 and 2% on Line 4.
- Line 1 peaks on weekdays at 6 am and 5 pm.
- Stations near the Financial District don't have more delays than other Line 1 stations.

**What makes them severe**

| Cause group | Delays of 5+ min | Share reaching 15+ min |
|---|---|---|
| Fire, weather and debris | 257 | 43% |
| Person at track level | 633 | 42% |
| Medical | 1,405 | 24% |
| Passenger behaviour and security | 2,705 | 21% |
| Other or undocumented | 290 | 14% |
| Signals, track, power and communications | 1,977 | 13% |
| Staff and operations | 1,082 | 7% |
| Train equipment and condition | 1,559 | 7% |
| Passenger alarm | 439 | 0.2% |

**How well the models predict**

| Question | Result |
|---|---|
| Will a delay begin this hour? | AUC 0.58 |
| Will a 5+ minute delay reach 15 minutes? | AUC 0.74 from the incident code; 0.67 from the nine groups |
| How many minutes will it last? | Average error 3.58 min, against 3.90 for always guessing the median |

**What the severity model taught us**
- Knowing the time and place adds nothing measurable once the cause is known.
- The probabilities can be trusted on average: where the model predicted about 38%, 37% actually became severe.

**Why grouping causes loses accuracy**

Once an incident has happened, the exact code predicts whether the delay will reach 15 minutes better than its group does. A group gives every code inside it the same average risk, even when the codes behave very differently:

| Group | Group average | Codes inside it |
|---|---|---|
| Fire, weather and debris | 43% | Fire/smoke plan B 73%, weather reports 25% |
| Person at track level | 42% | Train contact with a person 79%, unauthorized at track level 39% |
| Medical | 24% | Taken to hospital 35%, medical aid refused 17% |

The group average is too low for the serious codes and too high for the mild ones. In testing, the nine groups gave only about half of the improvement over the baseline that exact codes gave (AUC 0.67 against 0.74). This is also why passenger alarms (0.2%) were kept out of the medical group.

The app follows the same idea. It shows each group's common incident types and combines those with fewer than 50 delays into one bar. This only tidies the display: the model still uses every exact code.

So we use **groups to explain** the results, because nine categories are easy to read, and **exact codes to predict**, because they keep the detail.

**The final test on 2026**

The severity model learned from 2024–2025 and was scored once on 4,275 delays from January to November 2026.

| What the model knows | Brier score | AUC |
|---|---|---|
| Overall rate only | 0.1264 | 0.50 |
| Cause group | 0.1190 | 0.67 |
| Exact incident code | 0.1095 | 0.76 |

- **It held up.** The exact code was still clearly better than groups, and groups were better than nothing.
- **It overestimated risk.** It expected 17.4% of delays to become severe, and 14.8% did. "Ill customer on train, medical aid refused" accounts for about 43% of the gap: its severe rate fell from 17% to 7.5%. We don't know why. We looked into this after the test and did not change the model.
- **All 33 `SUL` delays stayed under 15 minutes**, so the average rate was too high for that code. It is too few to matter overall.

The lesson: the *ranking* of causes by risk is stable, but the exact *rates* drift, so a model in real use would need regular updating.

## What we can't claim

- **Causes are not proven.** We show what goes together with delays, not what would happen if something changed.
- **The severity result isn't a live prediction tool.** Codes such as "Transported" describe how an incident ended, so they may be recorded afterwards.
- **Rare extreme delays are predicted poorly.**
- **Two years is too short** to confirm seasonal patterns or the effect of extreme weather.
- **Cause groups are our own judgment**, not an official TTC classification.

## Words worth knowing

- **Baseline:** a very simple prediction that a real model has to beat.
- **MAE (mean absolute error):** how many minutes off a prediction is, on average.
- **AUC:** how well a model ranks yes above no. 0.5 is guessing and 1.0 is perfect.
- **Brier score:** how close predicted probabilities are to what happened. Lower is better.
- **Calibration:** whether things predicted at 30% really happen about 30% of the time.
- **Data leakage:** using information you wouldn't have at prediction time.
- **95% range:** a rough indication of how much a figure could vary by chance.

## Practice questions for presenting

Answer each one out loud in your own words first, then open the key points to check yourself.

**1. Why isn't a zero-minute record the same as "no delay"?**

<details><summary>Key points</summary>

- Every row exists because something went wrong; zero minutes means it didn't hold up service.
- When service runs normally, nobody writes a row.
- So we built a table of every operating hour, to include the quiet ones.

</details>

**2. Why can't you use tomorrow's recorded weather?**

<details><summary>Key points</summary>

- It doesn't exist yet when the prediction is made, so using it is data leakage.
- A weather *forecast* would be fair, but testing that needs archived forecasts.
- We tested recorded weather as a best case, and it still didn't help.

</details>

**3. Why did you use groups to explain but exact codes to predict?**

<details><summary>Key points</summary>

- Nine groups are easy to read, but each one averages codes that behave differently.
- On the 2026 test, exact codes reached an AUC of 0.76 and groups reached 0.67.
- Rare codes borrow from their group's rate, because a few delays can't give a reliable rate.

</details>

**4. What went wrong in the 2026 test?**

<details><summary>Key points</summary>

- The model overestimated risk: it expected 17.4% of delays to become severe, and 14.8% did.
- One medical code accounts for about 43% of the gap, and we don't know why its rate fell.
- The ranking of causes held up, but the rates drifted, so a model in real use would need updating.

</details>

## What comes next

The planned analysis is complete. Possible extensions, none of them started:

- Find out when the TTC records incident codes, which decides whether live forecasting is realistic.
- Add more years, to study extreme weather and seasonal patterns properly.
- Refit the model regularly, since the 2026 test showed that severity rates drift.

## How to Deploy

To deploy the streamlit application, enter "python -m streamlit run app.py" in the VS Code terminal, from the project folder. 

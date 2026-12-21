"""Draw the exploratory charts, using 2024-2025 only."""

from pathlib import Path
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.ttc_delay.explore_data import load_subway_codebook


HOLDOUT_START = "2026-01-01"
LINE_NAMES = {"YU": "Line 1", "BD": "Line 2", "SHP": "Line 4"}
SERVICE_HOURS = [*range(5, 24), 0, 1]
COLORS = {"Weekday": "#257de0", "Weekend": "#f47230"}
LINE_COLORS = {"YU": "#257de0", "BD": "#f47230", "SHP": "#00b894"}
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def rate_by_hour(line_hours):
    """Share of hours with a new delay, by line, day type and hour.

    Hours after midnight belong to the previous day's service, so 1:00 on
    Saturday counts as Friday. Weekend hours before 8:00 are left out because
    only Saturday has service then.
    """
    data = line_hours.copy()
    service_day = (data["hour_start"] - pd.Timedelta(hours=5)).dt.dayofweek
    data["day_type"] = np.where(service_day.ge(5), "Weekend", "Weekday")
    data = data[~(data["day_type"].eq("Weekend") & data["hour"].between(5, 7))]
    rates = (
        data.groupby(["line", "day_type", "hour"])["delayed"]
        .agg(rate="mean", hours="size")
        .reset_index()
    )
    # Approximate 95% margin for a proportion.
    rates["margin"] = 1.96 * np.sqrt(
        rates["rate"] * (1 - rates["rate"]) / rates["hours"]
    )
    return rates


def rate_by_month(line_hours):
    month = line_hours["hour_start"].dt.to_period("M").dt.to_timestamp()
    return line_hours.groupby(["line", month.rename("month")])["delayed"].mean()


def minutes_by_cause(incidents, codebook, top=10):
    code = incidents["Code"].astype("string").str.strip().str.upper()
    minutes = incidents.groupby(code)["Min Delay"].sum().sort_values(ascending=False)
    names = codebook.set_index("Code")["description"]
    table = (minutes / minutes.sum()).head(top).rename("share").to_frame()
    table["cause"] = [names.get(value, f"Code {value}") for value in table.index]
    return table


def _style(axis, grid="y"):
    axis.spines[:].set_visible(False)
    axis.tick_params(length=0, labelcolor=MUTED, labelsize=10)
    axis.set_axisbelow(True)
    if grid:
        axis.grid(axis=grid, color=GRID, linewidth=0.8)


def _titles(figure, title, subtitle):
    figure.text(0.02, 0.97, title, fontsize=15, weight="bold", color=INK, va="top")
    figure.text(0.02, 0.90, subtitle, fontsize=10.5, color=MUTED, va="top")


def plot_hours(rates):
    figure, axes = plt.subplots(1, 3, figsize=(12, 4.8), sharey=True)
    for axis, (line, name) in zip(axes, LINE_NAMES.items()):
        for day_type, color in COLORS.items():
            part = rates[rates["line"].eq(line) & rates["day_type"].eq(day_type)]
            part = part.set_index("hour").reindex(SERVICE_HOURS)
            x = np.arange(len(SERVICE_HOURS))
            axis.fill_between(
                x,
                (part["rate"] - part["margin"]).clip(lower=0),
                part["rate"] + part["margin"],
                color=color,
                alpha=0.12,
                linewidth=0,
            )
            axis.plot(x, part["rate"], color=color, linewidth=2, label=day_type)
        ticks = [SERVICE_HOURS.index(hour) for hour in (5, 8, 12, 17, 21, 1)]
        axis.set_xticks(ticks, ["5am", "8am", "12pm", "5pm", "9pm", "1am"])
        axis.set_title(name, loc="left", fontsize=12, color=INK)
        axis.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
        _style(axis)
        axis.spines["bottom"].set(visible=True, color=AXIS)
    axes[0].set_ylim(0, 0.6)
    figure.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper right", bbox_to_anchor=(0.985, 0.985), ncols=2,
        frameon=False, labelcolor=MUTED,
    )
    _titles(
        figure,
        "Delays start most often on Line 1, with weekday peaks at 6am and 5pm",
        "Share of hours in which a delay of 5+ minutes began, 2024–2025. "
        "Shading: approximate 95% range.",
    )
    figure.subplots_adjust(left=0.05, right=0.985, top=0.76, bottom=0.09, wspace=0.08)
    return figure


def plot_months(rates):
    figure, axis = plt.subplots(figsize=(10, 4.8))
    for line, name in LINE_NAMES.items():
        values = rates.loc[line]
        axis.plot(values.index, values, color=LINE_COLORS[line], linewidth=2)
        axis.plot(
            values.index[-1], values.iloc[-1], "o", color=LINE_COLORS[line],
            markersize=8, markeredgecolor="white", markeredgewidth=1.5,
        )
        axis.annotate(
            f"{name}  {values.iloc[-1]:.0%}", (values.index[-1], values.iloc[-1]),
            xytext=(10, 0), textcoords="offset points", va="center", color=INK,
        )
    axis.set_ylim(0, 0.45)
    axis.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
    axis.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=(1, 4, 7, 10)))
    axis.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b\n%Y"))
    _style(axis)
    axis.spines["bottom"].set(visible=True, color=AXIS)
    _titles(
        figure,
        "On Line 1, January had the highest delay rate in both years",
        "Share of operating hours in which a delay of 5+ minutes began, by month",
    )
    figure.subplots_adjust(left=0.06, right=0.88, top=0.80, bottom=0.13)
    return figure


def plot_causes(causes):
    figure, axis = plt.subplots(figsize=(10, 5.2))
    ordered = causes.iloc[::-1]
    axis.barh(ordered["cause"], ordered["share"], height=0.55, color=COLORS["Weekday"])
    for position, share in enumerate(ordered["share"]):
        axis.text(share + 0.001, position, f"{share:.1%}", va="center", color=INK)
    _style(axis, grid=None)
    axis.set_xticks([])
    axis.tick_params(axis="y", labelcolor=INK)
    axis.spines["left"].set(visible=True, color=AXIS)
    _titles(
        figure,
        "Disorderly patrons account for the most delay minutes",
        f"Share of all recorded delay minutes, 2024–2025. The {len(causes)} largest "
        f"causes shown make up {causes['share'].sum():.0%}.",
    )
    figure.subplots_adjust(left=0.42, right=0.95, top=0.82, bottom=0.04)
    return figure


def main():
    parser = argparse.ArgumentParser(description="Draw the exploratory charts.")
    data_dir = Path("data/processed")
    parser.add_argument(
        "--line-hours", type=Path, default=data_dir / "modeling/line_hours.csv"
    )
    parser.add_argument(
        "--incidents", type=Path, default=data_dir / "ttc-subway-2024-2026.csv"
    )
    parser.add_argument(
        "--codebook", type=Path, default=Path("data/raw/ttc-subway-delay-codes.xlsx")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("reports/figures"))
    args = parser.parse_args()

    line_hours = pd.read_csv(args.line_hours, parse_dates=["hour_start"])
    line_hours = line_hours[line_hours["hour_start"].lt(HOLDOUT_START)]
    incidents = pd.read_csv(args.incidents)
    incidents = incidents[incidents["Date"].lt(HOLDOUT_START)]

    figures = {
        "delay_rate_by_hour": plot_hours(rate_by_hour(line_hours)),
        "delay_rate_by_month": plot_months(rate_by_month(line_hours)),
        "delay_minutes_by_cause": plot_causes(
            minutes_by_cause(incidents, load_subway_codebook(args.codebook))
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, figure in figures.items():
        path = args.output_dir / f"{name}.png"
        figure.savefig(path, dpi=160)
        plt.close(figure)
        print(f"Written: {path}")


if __name__ == "__main__":
    main()

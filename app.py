"""Interactive explorer for the TTC delay project. Run: streamlit run app.py"""

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.ttc_delay.cause_groups import (
    CAUSE_GROUPS_PATH,
    DELAY_MINUTES,
    SEVERE_MINUTES,
    add_cause_group,
    severity_by_group,
)
from src.ttc_delay.delay_probability import HOLDOUT_START
from src.ttc_delay.plot_delays import LINE_NAMES, SERVICE_HOURS, rate_by_hour
from src.ttc_delay.severity_model import prepare_delays, severity_by_code


INCIDENTS_PATH = Path("data/processed/ttc-subway-2024-2026.csv")
LINE_HOURS_PATH = Path("data/processed/modeling/line_hours.csv")
FINAL_TEST_PATH = Path("reports/final_test")
FEW_DELAYS = 20
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"
PAGE_WIDTH = 1280  # Pixels. Raise it to spread the page out further.
SIDE_BY_SIDE = [1, 2]  # Width of the left column compared with the chart.
INK = "#5f5f5f"  # Chart lines and labels. Chosen for the light theme; dim on dark pages.
# Colours riders associate with each line, used only to identify lines.
LINE_COLORS = {"YU": "#f8c300", "BD": "#00923f", "SHP": "#a21a68"}
BADGE_TEXT = {"YU": "#1f1f1f", "BD": "#ffffff", "SHP": "#ffffff"}
HIGHLIGHTED_GROUPS = ["Fire, weather and debris", "Person at track level"]
# Chart labels go to the right of their point unless listed here.
LABELS_LEFT = ["Passenger behaviour and security", "Staff and operations"]
LABELS_ABOVE = ["Signals, track, power and communications"]
LABELS_ABOVE_RIGHT = ["Fire, weather and debris"]
MODEL_NAMES = {
    "overall_rate": "Same rate for every delay",
    "group_rate": "Cause group",
    "incident_code": "Exact incident code",
}


def page_title():
    """Title with a thin strip in the three line colours."""
    st.title("TTC subway delay explorer")
    strip = "".join(
        f'<div style="flex:1;background:{color}"></div>'
        for color in LINE_COLORS.values()
    )
    st.html(f'<div style="display:flex;height:4px;max-width:180px">{strip}</div>')


def line_badge(line):
    """Numbered circle and name, like a station sign."""
    name = LINE_NAMES[line]
    st.html(
        '<div style="display:flex;align-items:center;gap:10px">'
        f'<span style="background:{LINE_COLORS[line]};color:{BADGE_TEXT[line]};'
        "width:32px;height:32px;border-radius:50%;display:flex;align-items:center;"
        f'justify-content:center;font-weight:700">{name.split()[-1]}</span>'
        f'<span style="font-size:1.15rem;font-weight:600">{name}</span></div>'
    )


@st.cache_data
def load_incidents():
    """Return 2024-2025 incidents and the cause group table."""
    incidents = pd.read_csv(INCIDENTS_PATH)
    incidents = incidents[pd.to_datetime(incidents["Date"]).lt(HOLDOUT_START)]
    return incidents, pd.read_csv(CAUSE_GROUPS_PATH, keep_default_na=False)


@st.cache_data
def load_overview():
    incidents, groups = load_incidents()
    minutes = incidents.loc[incidents["Min Delay"].ge(DELAY_MINUTES), "Min Delay"]
    severe = minutes.ge(SEVERE_MINUTES)
    table = severity_by_group(add_cause_group(incidents, groups)).reset_index()
    return table, severe.mean(), minutes[severe].sum() / minutes.sum()


def overview_chart(table):
    data = table.assign(
        highlight=table["cause_group"].isin(HIGHLIGHTED_GROUPS),
        side="right",
    )
    data.loc[data["cause_group"].isin(LABELS_LEFT), "side"] = "left"
    data.loc[data["cause_group"].isin(LABELS_ABOVE), "side"] = "above"
    data.loc[data["cause_group"].isin(LABELS_ABOVE_RIGHT), "side"] = "above right"
    color = alt.condition("datum.highlight", alt.value(BLUE), alt.value(GRAY))
    x = alt.X(
        "delays:Q",
        title="Number of delays of 5+ minutes",
        scale=alt.Scale(domain=[0, max(data["delays"].max() * 1.05, 1)]),
        axis=alt.Axis(format=",.0f", grid=False, tickCount=6),
    )

    def y(field):
        return alt.Y(
            f"{field}:Q",
            title="Share that reached 15+ minutes",
            scale=alt.Scale(domain=[0, max(0.55, data["high"].max())]),
            axis=alt.Axis(format=".0%", tickCount=6),
        )

    base = alt.Chart(data).encode(x=x)
    ranges = base.mark_rule(strokeWidth=2, opacity=0.4).encode(
        y=y("low"), y2="high:Q", color=color
    )
    points = base.mark_circle(size=130, opacity=1).encode(
        y=y("severe_share"),
        color=color,
        tooltip=[
            alt.Tooltip("cause_group:N", title="Cause group"),
            alt.Tooltip("delays:Q", title="Delays of 5+ minutes", format=","),
            alt.Tooltip("severe_share:Q", title="Reached 15+ minutes", format=".1%"),
        ],
    )

    def labels(side, field, **placement):
        return (
            base.transform_filter(alt.datum.side == side)
            .mark_text(color=INK, fontSize=12, **placement)
            .encode(y=y(field), text="cause_group:N")
        )

    return (
        ranges
        + points
        + labels("right", "severe_share", align="left", dx=10)
        + labels("left", "severe_share", align="right", dx=-10)
        + labels("above", "high", align="center", dy=-8)
        + labels("above right", "high", align="left", dx=-4, dy=-8)
    ).properties(height=440)


def overview_page():
    st.header("The cause of a delay says the most about how bad it gets")
    st.write(
        "Fires, bad weather, debris and people at track level account for few "
        "delays, but those delays are the most likely to last 15 minutes or more."
    )
    if missing(INCIDENTS_PATH, "load_data"):
        return
    table, severe_share, minutes_share = load_overview()

    left, right = st.columns(SIDE_BY_SIDE, gap="large")
    left.metric("Delays of 5+ min that reach 15 min", f"{severe_share:.0%}")
    left.metric("Their share of the minutes lost", f"{minutes_share:.0%}")
    left.write("A small share of delays accounts for almost half of the lost time.")
    right.altair_chart(overview_chart(table))
    st.caption(
        "Delays by cause group, 2024 and 2025. Vertical lines show an approximate "
        "95% range. Hover over a point for its numbers."
    )


@st.cache_data
def load_severity():
    incidents, groups = load_incidents()
    table = severity_by_code(prepare_delays(incidents, groups))
    return table.join(groups.set_index("code")["description"])


def comparison_chart(row):
    bars = pd.DataFrame(
        {
            "label": ["This incident type", "Its cause group", "All delays"],
            "share": [row["estimate"], row["group_rate"], row["overall_rate"]],
        }
    )
    base = alt.Chart(bars).encode(
        y=alt.Y("label:N", sort=None, title=None, axis=alt.Axis(labelLimit=200)),
        x=alt.X(
            "share:Q",
            title="Estimated share reaching 15+ minutes",
            scale=alt.Scale(domain=[0, 1]),
            axis=alt.Axis(format=".0%", tickCount=5),
        ),
        tooltip=[
            alt.Tooltip("label:N", title="Compared"),
            alt.Tooltip("share:Q", title="Share", format=".1%"),
        ],
    )
    color = alt.condition(
        alt.datum.label == "This incident type",
        alt.value(BLUE),
        alt.value(GRAY),
    )
    return base.mark_bar(size=24, cornerRadiusEnd=4).encode(color=color).properties(
        height=240
    )


def missing(path, command):
    """Show how to build a missing file. Returns True if it is missing."""
    if path.exists():
        return False
    st.error(
        f"This page's data hasn't been built yet. Run the `{command}` command in "
        "the README, then reload."
    )
    return True


def severity_page():
    st.header("How serious do delays get?")
    st.write(
        "Choose an incident type to see how often past delays like it, lasting at "
        "least 5 minutes, went on to reach 15 minutes. This describes delays from "
        "2024 and 2025. **It is not a live forecast.**"
    )
    if missing(INCIDENTS_PATH, "load_data"):
        return

    table = load_severity()

    def label(code):
        description = table.loc[code, "description"]
        if description == "Not in codebook":
            return f"Unidentified code {code}"
        return f"{description} ({code})"

    left, right = st.columns(SIDE_BY_SIDE, gap="large")
    code = left.selectbox(
        "Incident type",
        table.sort_values("delays", ascending=False).index,
        format_func=label,
        help="Most common first. Type to search.",
    )
    row = table.loc[code]
    delays, severe = int(row["delays"]), int(row["severe"])

    left.caption(f"Cause group: {row['cause_group']}")
    left.metric("Estimated share reaching 15+ min", f"{row['estimate']:.1%}")
    left.metric("Past delays of 5+ min", f"{delays:,}")
    left.metric("Of those, reached 15+ min", f"{severe:,}")

    right.altair_chart(comparison_chart(row))

    if delays < FEW_DELAYS:
        right.warning(
            f"Only {delays} past delay{'s' if delays != 1 else ''} of this type, so "
            "the estimate leans mostly on its cause group."
        )
    with right.expander("How to read this"):
        st.markdown(
            "- **Why it isn't a forecast.** Incident codes may be recorded or "
            "changed after an incident ends.\n"
            "- **The estimate can differ from the raw share.** Each type is blended "
            "with its cause group, and types with fewer delays lean on it more.\n"
            "- **It may run high.** When tested on 2026 data, the model expected "
            "17.4% of delays to become severe, and 14.8% did."
        )


@st.cache_data
def load_hourly_rates():
    line_hours = pd.read_csv(LINE_HOURS_PATH, parse_dates=["hour_start"])
    return rate_by_hour(line_hours[line_hours["hour_start"].lt(HOLDOUT_START)])


def hour_label(hour):
    return f"{hour % 12 or 12} {'am' if hour < 12 else 'pm'}"


def hourly_chart(rates, color):
    data = rates.assign(
        label=rates["hour"].map(hour_label),
        low=(rates["rate"] - rates["margin"]).clip(lower=0),
        high=rates["rate"] + rates["margin"],
    )
    base = alt.Chart(data).encode(
        x=alt.X(
            "label:N",
            sort=[hour_label(hour) for hour in SERVICE_HOURS],
            title=None,
            axis=alt.Axis(labelAngle=0, labelOverlap=True),
        )
    )
    scale = alt.Scale(domain=[0, 0.6])
    band = base.mark_area(color=color, opacity=0.35).encode(
        y=alt.Y("low:Q", scale=scale, title="Share of hours", axis=alt.Axis(format=".0%", tickCount=6)),
        y2="high:Q",
    )
    line = base.mark_line(
        color=INK, strokeWidth=2, point=alt.OverlayMarkDef(size=45, color=INK)
    ).encode(
        y=alt.Y("rate:Q", scale=scale),
        tooltip=[
            alt.Tooltip("label:N", title="Hour starting"),
            alt.Tooltip("rate:Q", title="Share of hours", format=".1%"),
            alt.Tooltip("hours:Q", title="Hours observed", format=","),
        ],
    )
    return (band + line).properties(height=380)


def patterns_page():
    st.header("When do delays begin?")
    st.write(
        "The share of hours in which a delay of 5 or more minutes began, "
        "in 2024 and 2025."
    )
    if missing(LINE_HOURS_PATH, "build_line_hours"):
        return
    rates = load_hourly_rates()

    left, right = st.columns(SIDE_BY_SIDE, gap="large")
    line = left.selectbox("Line", list(LINE_NAMES), format_func=LINE_NAMES.get)
    day_type = left.radio("Day", ["Weekday", "Weekend"], horizontal=True)
    chosen = rates[rates["line"].eq(line) & rates["day_type"].eq(day_type)]
    if chosen.empty:
        right.info("There are no hours to show for this choice.")
        return

    average = (chosen["rate"] * chosen["hours"]).sum() / chosen["hours"].sum()
    peak = chosen.loc[chosen["rate"].idxmax()]
    left.metric("Average across the day", f"{average:.0%}")
    left.metric("Highest hour", f"{hour_label(peak['hour'])} ({peak['rate']:.0%})")
    with right:
        line_badge(line)
        st.altair_chart(hourly_chart(chosen, LINE_COLORS[line]))
        st.caption(
            "Shading: approximate 95% range. Hours after midnight count toward the "
            "previous day. Weekends start at 8 am, because only Saturday has earlier "
            "service."
        )
    if line == "SHP":
        right.info(
            "Line 4 has few recorded delays, and on some days no records at all, so "
            "its pattern is uncertain."
        )


def band_label(interval):
    """Turn a saved band such as '(0.05, 0.1]' into '5–10%'."""
    low, high = (float(part) for part in interval.strip("([])").split(","))
    return f"{max(low, 0):.0%}".rstrip("%") + f"–{high:.0%}"


def calibration_chart(bands):
    labels = bands["incident_code"].map(band_label)
    data = (
        bands.assign(band=labels)
        .rename(columns={"predicted": "Predicted", "actual": "Actual"})
        .melt(["band", "delays"], ["Predicted", "Actual"], "kind", "share")
    )
    return (
        alt.Chart(data)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("band:N", sort=list(labels), title="Predicted risk", axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("kind:N", sort=["Predicted", "Actual"]),
            y=alt.Y("share:Q", title="Reached 15+ minutes", axis=alt.Axis(format=".0%")),
            color=alt.Color(
                "kind:N",
                title=None,
                scale=alt.Scale(domain=["Predicted", "Actual"], range=[BLUE, ORANGE]),
                legend=alt.Legend(orient="top"),
            ),
            tooltip=[
                alt.Tooltip("kind:N", title="Rate"),
                alt.Tooltip("share:Q", title="Share", format=".1%"),
                alt.Tooltip("delays:Q", title="Delays", format=","),
            ],
        )
        .properties(height=360)
    )


def trust_page():
    st.header("How far can you trust it?")
    if missing(FINAL_TEST_PATH / "results.csv", "final_test"):
        return
    results = pd.read_csv(FINAL_TEST_PATH / "results.csv")
    results = results[results["subset"].eq("all_delays")].set_index("model")
    model = results.loc["incident_code"]

    st.write(
        "The severity model learned from 2024 and 2025, then was tested once on "
        f"{int(model['delays']):,} delays from 2026 that it had never seen."
    )
    left, right = st.columns(SIDE_BY_SIDE, gap="large")
    left.metric("AUC (0.5 is guessing)", f"{model['auc']:.2f}")
    left.metric("Predicted severe", f"{model['mean_prediction']:.1%}")
    left.metric("Actually severe", f"{model['actual_rate']:.1%}")
    with right:
        st.subheader("Did the predicted risk match what happened?")
        st.altair_chart(
            calibration_chart(pd.read_csv(FINAL_TEST_PATH / "calibration.csv"))
        )

    st.subheader("Did the detail help?")
    table = results.loc[list(MODEL_NAMES), ["brier", "auc"]].rename(index=MODEL_NAMES)
    table.columns = ["Brier score (lower is better)", "AUC (higher is better)"]
    table.index.name = "What the model knows"
    st.table(table.style.format("{:.4f}"))

    st.subheader("Limits")
    st.markdown(
        "- These results show what goes together with severe delays, not what "
        "causes them.\n"
        "- Incident codes may be recorded after an incident ends, so this has not "
        "been shown to work as a live forecast.\n"
        "- Severity rates changed in 2026, so the estimates would need regular "
        "updating.\n"
        "- The cause groups were made for this project and are not an official TTC "
        "classification."
    )


st.set_page_config(page_title="TTC delay explorer", layout="wide")
# Use the wide layout, but stop lines of text getting too long on big screens.
st.html(
    f"<style>.stMainBlockContainer {{max-width: {PAGE_WIDTH}px; "
    "padding: 3.5rem 3rem 4rem}</style>"
)
page_title()
overview_tab, severity_tab, patterns_tab, trust_tab = st.tabs(
    ["Overview", "Severity", "Delay patterns", "How far to trust it"]
)
with overview_tab:
    overview_page()
with severity_tab:
    severity_page()
with patterns_tab:
    patterns_page()
with trust_tab:
    trust_page()
st.caption(
    "Data: [TTC Subway Delay Data](https://open.toronto.ca/dataset/ttc-subway-delay-data/), "
    "City of Toronto. Contains information licensed under the Open Government "
    "Licence – Toronto. This is an independent student project, not a TTC product."
)

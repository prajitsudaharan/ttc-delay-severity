"""Interactive explorer for the TTC delay project. Run: streamlit run app.py"""

from base64 import b64encode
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
from src.ttc_delay.severity_model import (
    combine_rare_codes,
    prepare_delays,
    severity_by_code,
)


INCIDENTS_PATH = Path("data/processed/ttc-subway-2024-2026.csv")
LINE_HOURS_PATH = Path("data/processed/modeling/line_hours.csv")
FINAL_TEST_PATH = Path("reports/final_test")
COMMON_TYPE = 50  # Types with fewer delays are combined on the severity page.
ACCENT, GRAY = "#c8102e", "#9c9c9c"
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
# An original emblem, not the TTC logo.
EMBLEM = f"""
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 52 52">
  <rect width="52" height="52" rx="12" fill="{ACCENT}"/>
  <rect x="14" y="10" width="24" height="26" rx="6" fill="#ffffff"/>
  <rect x="18" y="15" width="16" height="9" rx="2" fill="{ACCENT}"/>
  <circle cx="19.5" cy="30" r="2" fill="{ACCENT}"/>
  <circle cx="32.5" cy="30" r="2" fill="{ACCENT}"/>
  <path d="M18 37 L14 43 M34 37 L38 43" stroke="#ffffff" stroke-width="3"
        stroke-linecap="round"/>
</svg>"""
STYLE = f"""
<style>
.stMainBlockContainer {{max-width: {PAGE_WIDTH}px; padding: 4.5rem 3rem 4rem}}
[class*="st-key-card"] {{
  background: #ffffff; border: 1px solid #e2dcd1; border-radius: 10px;
  padding: 1.25rem 1.5rem;
}}
.st-key-day_type button {{min-height: 3.25rem; cursor: pointer}}
.st-key-day_type button p {{font-size: 1.1rem; font-weight: 600}}
</style>"""
MODEL_NAMES = {
    "overall_rate": "Same rate for every delay",
    "group_rate": "Cause group",
    "incident_code": "Exact incident code",
}


def show_chart(chart):
    """Draw a chart that lets the card behind it show through."""
    st.altair_chart(chart.configure(background="transparent"))


def page_title():
    # Streamlit strips inline SVG, so the emblem is embedded as an image.
    source = "data:image/svg+xml;base64," + b64encode(EMBLEM.strip().encode()).decode()
    st.html(
        '<div style="display:flex;align-items:center;gap:16px">'
        f'<img src="{source}" width="52" height="52" alt="Subway train">'
        '<h1 style="margin:0;padding:0;font-size:2.5rem;font-weight:700">'
        "TTC Subway Delay Explorer</h1></div>"
    )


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
    color = alt.condition("datum.highlight", alt.value(ACCENT), alt.value(GRAY))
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
    ).properties(height=370)


def overview_page():
    st.write(
        "This project studies about 80,000 TTC subway incident records to find out "
        "what makes a delay serious. Its purpose is to show which causes tend to "
        "lead to long delays, so riders and planners can see where the most time is "
        "lost."
    )
    if missing(INCIDENTS_PATH, "load_data"):
        return
    table, severe_share, minutes_share = load_overview()

    with st.container(key="card_overview"):
        st.subheader("The cause of a delay says the most about how bad it gets")
        left, right = st.columns([1, 2.6], gap="medium")
        left.metric("Delays of 5+ min that reach 15 min", f"{severe_share:.0%}")
        left.metric("Their share of the minutes lost", f"{minutes_share:.0%}")
        left.write(
            "Fires, bad weather, debris and people at track level (in red) account "
            "for few delays, but those delays are the most likely to last 15 "
            "minutes or more."
        )
        with right:
            show_chart(overview_chart(table))
        st.caption(
            "Delays by cause group, 2024 and 2025. Vertical lines show an "
            "approximate 95% range. Hover over a point for its numbers."
        )


@st.cache_data
def load_severity():
    incidents, groups = load_incidents()
    table = severity_by_code(prepare_delays(incidents, groups))
    # The TTC codebook misspells "Police"; correct it on screen only.
    names = groups.set_index("code")["description"].str.replace("Polce", "Police")
    return table.join(names)


def types_chart(types, overall_rate):
    """Bars for each incident type, red where the risk is above average."""
    data = types.assign(above=types["estimate"].gt(overall_rate))
    top = data["estimate"].max() * 1.15
    x = alt.X("estimate:Q", axis=None, scale=alt.Scale(domain=[0, top]))
    base = alt.Chart(data).encode(
        y=alt.Y(
            "description:N",
            sort=list(data["description"]),
            title=None,
            axis=alt.Axis(labelLimit=340, labelFontSize=13),
        ),
        x=x,
        tooltip=[
            alt.Tooltip("description:N", title="Incident type"),
            alt.Tooltip("estimate:Q", title="Estimated share", format=".1%"),
            alt.Tooltip("delays:Q", title="Delays of 5+ minutes", format=","),
            alt.Tooltip("severe:Q", title="Reached 15+ minutes", format=","),
        ],
    )
    bars = base.mark_bar(size=20, cornerRadiusEnd=4).encode(
        color=alt.condition("datum.above", alt.value(ACCENT), alt.value(GRAY))
    )
    values = base.mark_text(align="left", dx=8, fontSize=13, color=INK).encode(
        text=alt.Text("estimate:Q", format=".1%")
    )
    return (bars + values).properties(height=60 + 38 * len(data))


def missing(path, command):
    """Show how to build a missing file. Returns True if it is missing."""
    if path.exists():
        return False
    st.error(
        f"This page's data hasn't been built yet. Run the `{command}` command in "
        "the README, then reload."
    )
    return True


def color_legend(*entries):
    """Show what each bar colour means, as (colour, meaning) pairs."""
    items = "".join(
        '<span style="display:inline-flex;align-items:center;gap:0.5rem">'
        f'<span style="width:14px;height:14px;border-radius:3px;background:{color}">'
        f"</span>{meaning}</span>"
        for color, meaning in entries
    )
    st.html(
        '<div style="display:flex;flex-wrap:wrap;gap:0.4rem 1.5rem;'
        f'font-size:0.9rem">{items}</div>'
    )


def severity_page():
    st.header("How serious do delays get?")
    st.write(
        "Choose a cause to see how often its past delays, lasting at least 5 "
        "minutes, went on to reach 15 minutes. This describes delays from 2024 and "
        "2025. **It is not a live forecast.**"
    )
    if missing(INCIDENTS_PATH, "load_data"):
        return

    table = load_severity()
    totals = table.groupby("cause_group")["delays"].sum()
    left, right = st.columns(SIDE_BY_SIDE, gap="large")
    group = left.selectbox(
        "Cause", totals.sort_values(ascending=False).index, help="Most common first."
    )
    chosen = table[table["cause_group"].eq(group)]
    delays, severe = chosen["delays"].sum(), chosen["severe"].sum()
    overall_rate = chosen["overall_rate"].iloc[0]
    left.metric("Share reaching 15+ min", f"{severe / delays:.1%}")
    left.metric("Past delays of 5+ min", f"{delays:,}")
    left.metric("Of those, reached 15+ min", f"{severe:,}")

    with right.container(key="card_severity"):
        st.markdown("**Estimated share reaching 15+ minutes, by incident type**")
        types = combine_rare_codes(chosen, COMMON_TYPE)
        color_legend(
            (ACCENT, f"Above the {overall_rate:.0%} average for all delays"),
            (GRAY, "At or below that average"),
        )
        show_chart(types_chart(types, overall_rate))
        st.caption(
            f"Types with fewer than {COMMON_TYPE} delays are combined. Hover over a "
            "bar for its numbers."
        )
    with right.expander("How to read this"):
        st.markdown(
            "- **Why it isn't a forecast.** Incident codes may be recorded or "
            "changed after an incident ends.\n"
            "- **Estimates can differ from the raw share.** Each type is blended "
            "with its cause, and types with fewer delays lean on it more.\n"
            "- **They may run high.** When tested on 2026 data, the model expected "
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
            axis=alt.Axis(
                labelAngle=0, values=["5 am", "10 am", "3 pm", "8 pm", "1 am"]
            ),
        )
    )
    scale = alt.Scale(domain=[0, 0.6])
    band = base.mark_area(color=color, opacity=0.35).encode(
        y=alt.Y("low:Q", scale=scale, title="Hours with a delay", axis=alt.Axis(format=".0%", tickCount=6)),
        y2="high:Q",
    )
    line = base.mark_line(
        color=INK, strokeWidth=2, point=alt.OverlayMarkDef(size=45, color=INK)
    ).encode(
        y=alt.Y("rate:Q", scale=scale),
        tooltip=[
            alt.Tooltip("label:N", title="Hour starting"),
            alt.Tooltip("rate:Q", title="Hours with a delay", format=".1%"),
            alt.Tooltip("hours:Q", title="Days counted", format=","),
        ],
    )
    return (band + line).properties(height=280)


def line_card(line, chosen):
    """Show one line's average, highest hour and hourly pattern."""
    with st.container(key=f"card_{line}"):
        line_badge(line)
        if chosen.empty:
            st.info("There are no hours to show for this choice.")
            return
        average = (chosen["rate"] * chosen["hours"]).sum() / chosen["hours"].sum()
        peak = chosen.loc[chosen["rate"].idxmax()]
        st.metric("Average across the day", f"{average:.0%}")
        st.metric(
            "Highest hour", f"{hour_label(peak['hour'])} ({peak['rate']:.0%})"
        )
        show_chart(hourly_chart(chosen, LINE_COLORS[line]))


def reading_example(chosen, day_type):
    """Put Line 1's highest point into words, so the charts are easy to read."""
    if chosen.empty:
        return
    peak = chosen.loc[chosen["rate"].idxmax()]
    days = "weekdays" if day_type == "Weekday" else "weekend days"
    st.info(
        f"**How to read the charts:** the {hour_label(peak['hour'])} point for Line 1 "
        f"is at {peak['rate']:.0%}. That means a delay began during that hour on "
        f"about {peak['rate'] * 100:.0f} of every 100 {days}."
    )


def patterns_page():
    st.header("When do delays begin?")
    st.write(
        "How often a delay of 5 or more minutes began in each hour of the day, "
        "based on 2024 and 2025. **Higher means delays were more common.**"
    )
    if missing(LINE_HOURS_PATH, "build_line_hours"):
        return
    rates = load_hourly_rates()
    day_type = st.segmented_control(
        "Choose the type of day",
        ["Weekday", "Weekend"],
        default="Weekday",
        required=True,
        format_func=lambda day: f"{day}s",
        key="day_type",
        width="stretch",
    )
    rates = rates[rates["day_type"].eq(day_type)]
    reading_example(rates[rates["line"].eq("YU")], day_type)
    for column, line in zip(st.columns(len(LINE_NAMES), gap="medium"), LINE_NAMES):
        with column:
            line_card(line, rates[rates["line"].eq(line)])
    st.caption(
        "All three charts use the same scale. An hour with several delays counts "
        "once. Shading: approximate 95% range. Hours after midnight count toward the "
        "previous day. Weekends start at 8 am, because only Saturday has earlier "
        "service. Line 4 has few recorded delays, and on some days no records at "
        "all, so its pattern is uncertain."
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
            y=alt.Y("share:Q", title="Reached 15+ minutes", axis=alt.Axis(format=".0%", tickCount=5)),
            color=alt.Color(
                "kind:N",
                title=None,
                scale=alt.Scale(domain=["Predicted", "Actual"], range=[GRAY, ACCENT]),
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
    with right.container(key="card_trust"):
        st.subheader("Did the predicted risk match what happened?")
        show_chart(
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


st.set_page_config(page_title="TTC Subway Delay Explorer", layout="wide")
# The style also stops lines of text getting too long on big screens.
st.html(STYLE)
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

"""Interactive explorer for the TTC delay project. Run: streamlit run app.py"""

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.ttc_delay.cause_groups import CAUSE_GROUPS_PATH
from src.ttc_delay.delay_probability import HOLDOUT_START
from src.ttc_delay.severity_model import prepare_delays, severity_by_code


INCIDENTS_PATH = Path("data/processed/ttc-subway-2024-2026.csv")
FEW_DELAYS = 20


@st.cache_data
def load_severity():
    incidents = pd.read_csv(INCIDENTS_PATH)
    incidents = incidents[pd.to_datetime(incidents["Date"]).lt(HOLDOUT_START)]
    groups = pd.read_csv(CAUSE_GROUPS_PATH, keep_default_na=False)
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
        alt.value("#257de0"),
        alt.value("#9c9c9c"),
    )
    return base.mark_bar(size=22, cornerRadiusEnd=4).encode(color=color).properties(
        height=170
    )


def severity_page():
    st.title("How serious do TTC subway delays get?")
    st.write(
        "Choose an incident type to see how often past delays like it, lasting at "
        "least 5 minutes, went on to reach 15 minutes. This describes delays from "
        "2024 and 2025. **It is not a live forecast.**"
    )
    if not INCIDENTS_PATH.exists():
        st.error(
            "The incident table hasn't been built yet. Run the `load_data` command "
            "in the README, then reload this page."
        )
        st.stop()

    table = load_severity()

    def label(code):
        description = table.loc[code, "description"]
        if description == "Not in codebook":
            return f"Unidentified code {code}"
        return f"{description} ({code})"

    code = st.selectbox(
        "Incident type",
        table.sort_values("delays", ascending=False).index,
        format_func=label,
        help="Most common first. Type to search.",
    )
    row = table.loc[code]
    delays, severe = int(row["delays"]), int(row["severe"])

    left, middle, right = st.columns(3)
    left.metric("Estimated share reaching 15+ min", f"{row['estimate']:.1%}")
    middle.metric("Past delays of 5+ min", f"{delays:,}")
    right.metric("Of those, reached 15+ min", f"{severe:,}")
    st.caption(f"Cause group: {row['cause_group']}")

    st.altair_chart(comparison_chart(row))

    if delays < FEW_DELAYS:
        st.warning(
            f"Only {delays} past delay{'s' if delays != 1 else ''} of this type, so "
            "the estimate leans mostly on its cause group."
        )
    with st.expander("How to read this"):
        st.markdown(
            "- **Why it isn't a forecast.** Incident codes may be recorded or "
            "changed after an incident ends.\n"
            "- **The estimate can differ from the raw share.** Each type is blended "
            "with its cause group, and types with fewer delays lean on it more.\n"
            "- **It may run high.** When tested on 2026 data, the model expected "
            "17.4% of delays to become severe, and 14.8% did."
        )
    st.caption("Data: City of Toronto, TTC Subway Delay Data.")


st.set_page_config(page_title="TTC delay explorer", layout="centered")
severity_page()

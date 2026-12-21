"""Group TTC incident codes and measure how often each group turns severe."""

from pathlib import Path

import numpy as np
import pandas as pd


CAUSE_GROUPS_PATH = Path("data/reference/cause_groups.csv")
DELAY_MINUTES = 5
SEVERE_MINUTES = 15


def add_cause_group(incidents, groups):
    """Add cause_group, and fail on any code the reference table does not list."""
    if groups["code"].duplicated().any():
        raise ValueError("Cause group table lists a code more than once")
    code = incidents["Code"].astype("string").str.strip().str.upper()
    grouped = code.map(groups.set_index("code")["group"])
    if grouped.isna().any():
        raise ValueError(f"Codes without a group: {sorted(set(code[grouped.isna()]))}")
    return incidents.assign(cause_group=grouped)


def severity_by_group(incidents):
    """Count delays of 5+ minutes and the share that reach 15+ minutes."""
    delays = incidents[incidents["Min Delay"].ge(DELAY_MINUTES)]
    table = (
        delays["Min Delay"]
        .ge(SEVERE_MINUTES)
        .groupby(delays["cause_group"])
        .agg(delays="size", severe="sum")
    )
    n, share = table["delays"], table["severe"] / table["delays"]
    # Wilson 95% interval, which stays within 0-100% for rare outcomes.
    z = 1.96
    centre = (share + z**2 / (2 * n)) / (1 + z**2 / n)
    margin = z * np.sqrt(share * (1 - share) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    table["severe_share"] = share
    table["low"], table["high"] = centre - margin, centre + margin
    return table.sort_values("severe_share", ascending=False)

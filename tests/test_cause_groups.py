import pandas as pd
import pytest

from src.ttc_delay.cause_groups import (
    CAUSE_GROUPS_PATH,
    add_cause_group,
    severity_by_group,
)


GROUPS = pd.DataFrame({"code": ["A", "B"], "group": ["Medical", "Signals"]})


def test_codes_are_cleaned_before_grouping():
    result = add_cause_group(pd.DataFrame({"Code": [" a ", "B"]}), GROUPS)
    assert result["cause_group"].tolist() == ["Medical", "Signals"]


def test_unknown_code_is_an_error():
    with pytest.raises(ValueError, match="NEW"):
        add_cause_group(pd.DataFrame({"Code": ["A", "NEW"]}), GROUPS)


def test_severity_ignores_short_delays_and_includes_the_boundary():
    incidents = pd.DataFrame(
        {"cause_group": "Medical", "Min Delay": [0, 4, 5, 14, 15, 60]}
    )
    row = severity_by_group(incidents).loc["Medical"]
    assert row["delays"] == 4
    assert row["severe_share"] == 0.5
    assert 0 < row["low"] < 0.5 < row["high"] < 1


def test_reference_table_is_complete_and_has_agreed_choices():
    groups = pd.read_csv(CAUSE_GROUPS_PATH, keep_default_na=False)
    assert groups["code"].is_unique
    assert groups["group"].ne("").all()
    chosen = groups.set_index("code")["group"]
    assert chosen["MUPAA"] == "Passenger alarm"
    assert chosen["SUO"] == "Passenger behaviour and security"
    assert chosen["PUOPO"] == "Signals, track, power and communications"
    assert chosen["MUSAN"] == "Train equipment and condition"

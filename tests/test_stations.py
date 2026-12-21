import pandas as pd
import pytest

from src.ttc_delay.stations import add_clean_station, parse_station


@pytest.mark.parametrize(
    ("raw", "line", "expected"),
    [
        ("KIPLING STATION", "BD", ("KIPLING", "station")),
        ("KENNEDY BD STATION (PL", "BD", ("KENNEDY", "station")),
        ("(APPROACHING) KENNEDY", "BD", ("KENNEDY", "station")),
        ("UNION STATION - KING", "YU", ("UNION", "segment")),
        ("W/O WARDEN TO E/O KENN", "BD", ("WARDEN", "segment")),
        ("WISLON STATION", "YU", ("WILSON", "station")),
        ("ST. CLAIR WEST", "YU", ("ST CLAIR WEST", "station")),
        ("DUNDAS WEST STATION", "BD", ("DUNDAS WEST", "station")),
        ("SHEPPARD-YONGE STATION", "SHP", ("SHEPPARD-YONGE", "station")),
        ("GREENWOOD YARD", "BD", ("GREENWOOD", "track")),
        ("SHEPPARD LINE", "SHP", ("OTHER", "other")),
        ("YONGE-UNIVERSITY", "YU", ("OTHER", "other")),
        ("BLOOR DANFORTH SUBWAY", "BD", ("OTHER", "other")),
        ("GUNN BUILDING", "YU", ("OTHER", "other")),
        (None, "YU", ("OTHER", "other")),
    ],
)
def test_parse_station(raw, line, expected):
    assert parse_station(raw, line) == expected


def test_renamed_stations_share_one_name():
    assert parse_station("DUNDAS STATION") == parse_station("TMU STATION")
    assert parse_station("EGLINTON WEST STATION") == parse_station(
        "CEDARVALE YU STATION"
    )


def test_interchange_platforms_are_kept_apart():
    assert parse_station("SPADINA BD STATION", "BD")[0] == "SPADINA BD"
    assert parse_station("SPADINA YUS STATION", "YU")[0] == "SPADINA YU"
    assert parse_station("ST GEORGE STATION", "BD")[0] == "ST GEORGE BD"


def test_add_clean_station_keeps_raw_label():
    frame = pd.DataFrame({"station": ["VMC STATION PL 2"], "line": ["YU"]})
    result = add_clean_station(frame)
    assert result.loc[0, "station"] == "VMC STATION PL 2"
    assert result.loc[0, "station_clean"] == "VAUGHAN METRO CENTRE"
    assert "station_clean" not in frame

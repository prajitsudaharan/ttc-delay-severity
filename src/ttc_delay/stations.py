"""Rule-based cleaning of the free-text TTC station field."""

import re

import pandas as pd


OTHER = "OTHER"

# Canonical name -> spellings seen in the source. Renamed stations share one name.
STATION_ALIASES = {
    "BATHURST": ["BATHUST"],
    "BAY": [],
    "BAYVIEW": [],
    "BESSARION": [],
    "BLOOR": [],
    "BROADVIEW": [],
    "CASTLE FRANK": [],
    "CEDARVALE": ["EGLINTON WEST"],
    "CHESTER": [],
    "CHRISTIE": ["CHRSTIE"],
    "COLLEGE": [],
    "COXWELL": [],
    "DAVISVILLE": [],
    "DON MILLS": [],
    "DONLANDS": [],
    "DOWNSVIEW PARK": [],
    "DUFFERIN": [],
    "DUNDAS WEST": [],
    "DUPONT": [],
    "EGLINTON": [],
    "FINCH": [],
    "FINCH WEST": [],
    "GLENCAIRN": [],
    "GREENWOOD": [],
    "HIGH PARK": [],
    "HIGHWAY 407": [],
    "ISLINGTON": [],
    "JANE": [],
    "KEELE": [],
    "KENNEDY": [],
    "KING": [],
    "KIPLING": ["KILPING"],
    "LANSDOWNE": [],
    "LAWRENCE": [],
    "LAWRENCE WEST": [],
    "LESLIE": [],
    "MAIN STREET": ["MAIN"],
    "MUSEUM": [],
    "NORTH YORK CENTRE": ["NORTH YORK CTR"],
    "OLD MILL": [],
    "OSGOODE": [],
    "OSSINGTON": [],
    "PAPE": [],
    "PIONEER VILLAGE": [],
    "QUEEN": [],
    "QUEEN'S PARK": ["QUEENS PARK"],
    "ROSEDALE": [],
    "ROYAL YORK": [],
    "RUNNYMEDE": [],
    "SHEPPARD": [],
    "SHEPPARD WEST": [],
    "SHEPPARD-YONGE": ["SHEPPARD YONGE"],
    "SHERBOURNE": [],
    "SPADINA": [],
    "ST ANDREW": [],
    "ST CLAIR": [],
    "ST CLAIR WEST": [],
    "ST GEORGE": [],
    "ST PATRICK": [],
    "SUMMERHILL": [],
    "TMU": ["DUNDAS"],
    "UNION": [],
    "VAUGHAN METRO CENTRE": ["VAUGHAN MC", "VMC"],
    "VICTORIA PARK": [],
    "WARDEN": [],
    "WELLESLEY": [],
    "WILSON": ["WISLON", "WILSO"],
    "WOODBINE": [],
    "YONGE": [],
    "YORK MILLS": [],
    "YORK UNIVERSITY": [],
    "YORKDALE": [],
}
_LOOKUP = {
    alias: name
    for name, aliases in STATION_ALIASES.items()
    for alias in [name, *aliases]
}
_NAMES = "|".join(re.escape(alias) for alias in sorted(_LOOKUP, key=len, reverse=True))
_PREFIX = re.compile(
    r"^\W*(?:(?:APPROACHING|APPRAOCHING|ENTERING|LEAVING|DEPARTING|EXITING"
    r"|[NSEW]/O)\b\W*)+"
)
_STATION = re.compile(rf"^({_NAMES})\b")
# "SHEPPARD LINE" or "BLOOR DANFORTH" name a whole line, not a station.
_LINE_NAME = re.compile(r"^\W*(?:LINE|DANFORTH|UNIVERS\w*)\b")
_TRACK = re.compile(
    r"\b(?:YARD|HOSTLER|WYE|PORTAL|TAIL|POCKET|CROSSOVER|BUILD\W?UP"
    r"|CENT(?:RE|ER) TRAC\w*)\b"
)
_SEGMENT = re.compile(rf"\b(?:TO|TOWARDS?|AND)\b|[-&]\s*(?:{_NAMES})\b")
# These interchanges have separate platforms per line and are reported separately.
_SPLIT_BY_LINE = {"SPADINA", "ST GEORGE"}


def parse_station(value, line=None):
    """Return (station, location_type) for one raw station label.

    Segments such as "UNION TO KING" are assigned to the first station named,
    because the source truncates labels and often cuts off the second one.
    """
    if pd.isna(value):
        return OTHER, "other"

    text = re.sub(r"\s+", " ", str(value).upper().replace("ST. ", "ST ")).strip()
    track = bool(_TRACK.search(text))
    text = _PREFIX.sub("", text)
    match = _STATION.match(text)
    if match is None or _LINE_NAME.match(text[match.end() :]):
        return OTHER, "track" if track else "other"

    station = _LOOKUP[match.group(1)]
    rest = text[match.end() :]
    if station in _SPLIT_BY_LINE:
        if re.match(r"^ BD\b", rest):
            station += " BD"
        elif re.match(r"^ YUS?\b", rest):
            station += " YU"
        elif line in {"YU", "BD"}:
            station += f" {line}"

    if track:
        return station, "track"
    if _SEGMENT.search(rest):
        return station, "segment"
    return station, "station"


def add_clean_station(frame):
    """Add station_clean and location_type, leaving the raw station untouched."""
    data = frame.copy()
    parsed = [
        parse_station(station, line)
        for station, line in zip(data["station"], data["line"])
    ]
    data["station_clean"] = [station for station, _ in parsed]
    data["location_type"] = [kind for _, kind in parsed]
    return data

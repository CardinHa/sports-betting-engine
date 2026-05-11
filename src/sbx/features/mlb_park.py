"""Ballpark run-factor features.

Park factors are the 3-year blended run-factor from Statcast/FanGraphs
(100 = league average; >100 = hitter-friendly; <100 = pitcher-friendly).
Normalised to a 0-centred float: (factor - 100) / 100.

Roof type affects totals in bad weather — encoded as a separate flag.
"""
from __future__ import annotations

# 3-year blended park run-factors (2022–2024 Statcast).
# Source: FanGraphs park factors table, runs/game, normalised to 100.
_PARK_RUN_FACTOR: dict[str, float] = {
    # Hitter-friendly
    "COL": 116,  # Coors Field
    "CIN": 107,  # Great American Ball Park
    "TEX": 106,  # Globe Life Field
    "BOS": 106,  # Fenway Park
    "MIL": 105,  # American Family Field
    "PHI": 105,  # Citizens Bank Park
    "CHC": 104,  # Wrigley Field
    "NYY": 103,  # Yankee Stadium
    "ARI": 103,  # Chase Field
    "TOR": 103,  # Rogers Centre
    # Near-neutral
    "ATL": 101,
    "HOU": 101,
    "LAD": 100,
    "NYM": 100,
    "STL": 100,
    "MIN": 100,
    "CLE": 99,
    "BAL": 99,
    "DET": 99,
    "KCR": 99,
    "WSH": 99,
    "ATH": 98,  # Oakland (now Sacramento, same factor applied)
    "TB":  98,
    "MIA": 98,
    "CHW": 98,
    # Pitcher-friendly
    "PIT": 97,
    "SEA": 97,  # T-Mobile Park — marine air suppresses offense
    "LAA": 97,
    "SFG": 96,  # Oracle Park — marine layer
    "SDP": 95,  # Petco Park
}

# Parks with retractable roofs (removes weather effect on totals).
_RETRACTABLE_ROOF = {"ARI", "TOR", "MIL", "HOU", "TEX", "MIA", "ATH"}

# Fixed-roof (dome) stadiums.
_DOME = {"TB"}


def park_features(home_team: str) -> dict[str, float]:
    """Return park run-factor and roof features keyed on home_team."""
    raw = _PARK_RUN_FACTOR.get(home_team, 100)
    has_roof = 1.0 if home_team in _RETRACTABLE_ROOF or home_team in _DOME else 0.0
    return {
        "park_run_factor": round((raw - 100) / 100, 4),  # centred on 0
        "park_has_roof": has_roof,
    }

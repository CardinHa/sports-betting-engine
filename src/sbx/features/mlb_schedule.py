"""Rest-days and travel-stress features for MLB games.

Queries the DB for each team's most recent prior game to derive:
  - rest_days         — calendar days since last game (capped at 7)
  - is_back_to_back   — 1.0 if rest_days == 1
  - away_travel_tz_delta — absolute timezone-hour difference between the
                           away team's home park and today's venue; proxy
                           for cross-country travel fatigue (0–3 hrs).

All features are prefixed by the caller (home_ / away_) via `schedule_features`.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Optional

from sqlalchemy import or_, select

from sbx.data.db import session_scope
from sbx.data.schema import Game

# Approximate UTC-standard-offset (hours) per team home city.
# Negative = west of UTC.  Used for travel-stress proxy only.
_TEAM_TZ_OFFSET: dict[str, int] = {
    # Eastern (UTC-5)
    "BOS": -5, "NYY": -5, "NYM": -5, "PHI": -5, "ATL": -5,
    "MIA": -5, "TOR": -5, "BAL": -5, "WSH": -5, "PIT": -5,
    "CLE": -5, "DET": -5, "TB": -5, "CIN": -5,
    # Central (UTC-6)
    "CHC": -6, "CHW": -6, "MIL": -6, "STL": -6, "MIN": -6,
    "KCR": -6, "HOU": -6, "TEX": -6,
    # Mountain (UTC-7)
    "COL": -7, "ARI": -7,
    # Pacific (UTC-8)
    "LAD": -8, "SFG": -8, "SDP": -8, "SEA": -8, "LAA": -8, "ATH": -8,
}

_DEFAULT_REST_DAYS = 3   # used when no prior game found in DB
_REST_CAP = 7            # days beyond which extra rest has no additional effect


def _last_game_date(team: str, before: date) -> Optional[date]:
    """Return the date of the most recent completed game for `team` before `before`."""
    cutoff = datetime(before.year, before.month, before.day, tzinfo=timezone.utc)
    with session_scope() as s:
        game = s.scalar(
            select(Game)
            .where(
                or_(Game.home_team == team, Game.away_team == team),
                Game.start_time_utc < cutoff,
                Game.status.in_(["final", "completed", "F"]),
            )
            .order_by(Game.start_time_utc.desc())
            .limit(1)
        )
    if game is None:
        return None
    return game.start_time_utc.date()


def _rest_days(team: str, game_date: date) -> float:
    last = _last_game_date(team, game_date)
    if last is None:
        return float(_DEFAULT_REST_DAYS)
    return float(min((game_date - last).days, _REST_CAP))


def _travel_tz_delta(away_team: str, home_team: str) -> float:
    """Absolute timezone-hour difference between away team's home city and venue."""
    away_tz = _TEAM_TZ_OFFSET.get(away_team, -6)
    home_tz = _TEAM_TZ_OFFSET.get(home_team, -6)
    return float(abs(away_tz - home_tz))


def schedule_features(home_team: str, away_team: str, game_date: date) -> dict[str, float]:
    """Return rest/travel features for both teams.

    Keys returned (no prefix):
      home_rest_days, home_is_back_to_back,
      away_rest_days, away_is_back_to_back,
      away_travel_tz_delta
    """
    home_rest = _rest_days(home_team, game_date)
    away_rest = _rest_days(away_team, game_date)
    return {
        "home_rest_days": home_rest,
        "home_is_back_to_back": 1.0 if home_rest <= 1.0 else 0.0,
        "away_rest_days": away_rest,
        "away_is_back_to_back": 1.0 if away_rest <= 1.0 else 0.0,
        "away_travel_tz_delta": _travel_tz_delta(away_team, home_team),
    }

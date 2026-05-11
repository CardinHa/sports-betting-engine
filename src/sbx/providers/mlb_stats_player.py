"""MLB Stats API player statistics provider.

Replaces the pybaseball stub with real season-to-date stats fetched from
the free MLB Stats API (no API key required).

Returns SP, RP (bullpen aggregate), and B (batter) PlayerStatDTOs for a
given team and as-of date, with no future leakage — all stats use
byDateRange ending the day before the game.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from sbx.core.logging import get_logger
from sbx.providers._http import get_json
from sbx.schemas import PlayerStatDTO

log = get_logger(__name__)

_BASE = "https://statsapi.mlb.com/api/v1"
_CACHE_DIR = Path("data/cache/statsapi")
_TTL_HIST = 7 * 24 * 3600.0   # 7 days — historical data never changes
_TTL_LIVE = 900.0              # 15 min for today's data

# Approximate MLB regular-season start (used for season derivation).
_SEASON_START_MONTH = 3
_SEASON_START_DAY = 20

# Caps to bound API call volume per fetch_recent() invocation.
_MAX_BULLPEN_CALLS = 12
_MAX_BATTER_CALLS = 15
_MIN_AB_FOR_BATTER = 10  # skip players with too few at-bats


def _season_of(as_of: date) -> int:
    """Return the MLB season year that `as_of` falls in."""
    if as_of.month < _SEASON_START_MONTH or (
        as_of.month == _SEASON_START_MONTH and as_of.day < _SEASON_START_DAY
    ):
        return as_of.year - 1
    return as_of.year


def _ttl(as_of: date) -> float:
    return _TTL_HIST if (date.today() - as_of).days >= 2 else _TTL_LIVE


def _hist_end_date(as_of: date) -> date:
    """For historical backfill, round endDate down to the nearest past Saturday.

    All games within the same calendar week share one cache entry per player,
    cutting live API calls by ~7x.  Max leakage = 6 days of extra stats, which
    is acceptable for training.  Live dates (within 7 days of today) use the
    exact prior-day endDate to keep recommendations accurate.

    Always clamped to at least the season start date so the API never receives
    an endDate before startDate (which returns HTTP 400 for early-April games).
    """
    season = _season_of(as_of)
    season_start = date(season, _SEASON_START_MONTH, _SEASON_START_DAY)
    if (date.today() - as_of).days <= 7:
        end = as_of - timedelta(days=1)
    else:
        # Saturday = weekday 5; roll back to the Saturday before as_of
        days_back = (as_of.weekday() - 5) % 7
        end = as_of - timedelta(days=days_back + 1)
    return max(end, season_start)


def _safe_float(v: Any, default: float) -> float:
    try:
        return float(str(v).replace(",", ""))
    except (TypeError, ValueError):
        return default


def _compute_fip(era: float, ip: float, k: float, bb: float, hr: float, hbp: float) -> float:
    """Approximate FIP from counting stats using a fixed league constant of 3.1."""
    if ip < 1.0:
        return era
    raw = (13.0 * hr + 3.0 * (bb + hbp) - 2.0 * k) / ip + 3.1
    return round(max(0.0, raw), 2)


def _splits_stat(data: dict) -> dict | None:
    """Extract the aggregate stat dict from an MLB stats API response."""
    stats_list = data.get("stats", [])
    if not stats_list:
        return None
    splits = stats_list[0].get("splits", [])
    if not splits:
        return None
    return splits[-1].get("stat")


class MlbStatsApiPlayerStats:
    """Fetch season-to-date player stats from MLB Stats API.

    Satisfies the PlayerStatsProvider protocol:
        fetch_recent(team_code, as_of) -> list[PlayerStatDTO]
    """

    # ------------------------------------------------------------------ #
    # Internal helpers                                                     #
    # ------------------------------------------------------------------ #

    def _team_id(self, team_code: str, season: int) -> int | None:
        data = get_json(
            f"{_BASE}/teams",
            params={"sportId": 1, "season": season},
            cache_dir=_CACHE_DIR,
            ttl=_TTL_HIST,
        )
        for team in data.get("teams", []):
            if team.get("abbreviation") == team_code:
                return int(team["id"])
        log.warning("mlb_team_not_found", team_code=team_code, season=season)
        return None

    def _roster(self, team_id: int, as_of: date) -> list[dict]:
        data = get_json(
            f"{_BASE}/teams/{team_id}/roster",
            params={
                "rosterType": "active",
                "date": as_of.isoformat(),
                "season": _season_of(as_of),
            },
            cache_dir=_CACHE_DIR,
            ttl=_ttl(as_of),
        )
        return data.get("roster", [])

    def _probable_sp_id(self, team_id: int, as_of: date) -> int | None:
        """Return the probable starting pitcher's player_id from the schedule, or None."""
        data = get_json(
            f"{_BASE}/schedule",
            params={
                "sportId": 1,
                "date": as_of.isoformat(),
                "teamId": team_id,
                "hydrate": "probablePitcher",
            },
            cache_dir=_CACHE_DIR,
            ttl=_ttl(as_of),
        )
        for day in data.get("dates", []):
            for game in day.get("games", []):
                for side in ("home", "away"):
                    t = game.get("teams", {}).get(side, {})
                    if t.get("team", {}).get("id") == team_id:
                        pp = t.get("probablePitcher")
                        if pp:
                            return int(pp["id"])
        return None

    def _pitcher_stats(self, player_id: int, as_of: date) -> dict | None:
        season = _season_of(as_of)
        data = get_json(
            f"{_BASE}/people/{player_id}/stats",
            params={
                "stats": "byDateRange",
                "group": "pitching",
                "season": season,
                "startDate": f"{season}-03-20",
                "endDate": _hist_end_date(as_of).isoformat(),
                "gameType": "R",
            },
            cache_dir=_CACHE_DIR,
            ttl=_ttl(as_of),
        )
        result = _splits_stat(data)
        if result is not None:
            return result
        # Fallback: use prior season when current-season stats aren't available yet.
        prior = season - 1
        fallback = get_json(
            f"{_BASE}/people/{player_id}/stats",
            params={"stats": "season", "group": "pitching", "season": prior, "gameType": "R"},
            cache_dir=_CACHE_DIR,
            ttl=_TTL_HIST,
        )
        return _splits_stat(fallback)

    def _batting_stats(self, player_id: int, as_of: date) -> dict | None:
        season = _season_of(as_of)
        data = get_json(
            f"{_BASE}/people/{player_id}/stats",
            params={
                "stats": "byDateRange",
                "group": "hitting",
                "season": season,
                "startDate": f"{season}-03-20",
                "endDate": _hist_end_date(as_of).isoformat(),
                "gameType": "R",
            },
            cache_dir=_CACHE_DIR,
            ttl=_ttl(as_of),
        )
        result = _splits_stat(data)
        if result is not None:
            return result
        prior = season - 1
        fallback = get_json(
            f"{_BASE}/people/{player_id}/stats",
            params={"stats": "season", "group": "hitting", "season": prior, "gameType": "R"},
            cache_dir=_CACHE_DIR,
            ttl=_TTL_HIST,
        )
        return _splits_stat(fallback)

    # ------------------------------------------------------------------ #
    # Public interface                                                     #
    # ------------------------------------------------------------------ #

    def fetch_recent(self, team_code: str, as_of: date) -> list[PlayerStatDTO]:
        season = _season_of(as_of)
        team_id = self._team_id(team_code, season)
        if team_id is None:
            return []

        roster = self._roster(team_id, as_of)
        stat_dt = datetime(as_of.year, as_of.month, as_of.day, tzinfo=timezone.utc)
        out: list[PlayerStatDTO] = []

        # --- Starting pitcher (SP) ---
        sp_id = self._probable_sp_id(team_id, as_of)
        if sp_id:
            raw = self._pitcher_stats(sp_id, as_of)
            if raw:
                era = _safe_float(raw.get("era"), 4.5)
                ip = _safe_float(raw.get("inningsPitched"), 0.0)
                k = _safe_float(raw.get("strikeOuts"), 0.0)
                bb = _safe_float(raw.get("baseOnBalls"), 0.0)
                hr = _safe_float(raw.get("homeRuns"), 0.0)
                hbp = _safe_float(raw.get("hitBatsmen"), 0.0)
                gs = max(1, int(raw.get("gamesStarted") or 1))
                out.append(PlayerStatDTO(
                    ext_id=str(sp_id),
                    name=f"player_{sp_id}",
                    team_code=team_code,
                    position="SP",
                    stat_date=stat_dt,
                    stats={
                        "era_30d": era,
                        "fip_30d": _compute_fip(era, ip, k, bb, hr, hbp),
                        "k_per_9_30d": round(k / ip * 9.0, 2) if ip > 0 else 7.0,
                        "bb_per_9_30d": round(bb / ip * 9.0, 2) if ip > 0 else 3.0,
                        "ip_per_start": round(ip / gs, 2),
                    },
                    source="mlb_statsapi",
                ))
            else:
                log.warning("mlb_sp_stats_empty", player_id=sp_id, as_of=as_of.isoformat())

        # --- Bullpen (RP) aggregate ---
        # The active roster uses abbreviation="P" for all pitchers regardless of role.
        # Treat every pitcher who isn't the probable SP as potential bullpen.
        rp_ids = [
            int(p["person"]["id"])
            for p in roster
            if p.get("position", {}).get("type") == "Pitcher"
            and int(p["person"]["id"]) != (sp_id or -1)
        ]
        bp_eras: list[float] = []
        bp_fips: list[float] = []
        for rp_id in rp_ids[:_MAX_BULLPEN_CALLS]:
            raw = self._pitcher_stats(rp_id, as_of)
            if not raw:
                continue
            ip = _safe_float(raw.get("inningsPitched"), 0.0)
            if ip < 1.0:
                continue
            era = _safe_float(raw.get("era"), 4.5)
            k = _safe_float(raw.get("strikeOuts"), 0.0)
            bb = _safe_float(raw.get("baseOnBalls"), 0.0)
            hr = _safe_float(raw.get("homeRuns"), 0.0)
            hbp = _safe_float(raw.get("hitBatsmen"), 0.0)
            bp_eras.append(era)
            bp_fips.append(_compute_fip(era, ip, k, bb, hr, hbp))

        if bp_eras:
            out.append(PlayerStatDTO(
                ext_id=None,
                name=f"{team_code}_bullpen",
                team_code=team_code,
                position="RP",
                stat_date=stat_dt,
                stats={
                    "bullpen_era_30d": round(sum(bp_eras) / len(bp_eras), 2),
                    "bullpen_fip_30d": round(sum(bp_fips) / len(bp_fips), 2),
                },
                source="mlb_statsapi",
            ))

        # --- Batters (B) ---
        _BATTER_POS = {"C", "1B", "2B", "3B", "SS", "LF", "CF", "RF", "DH", "OF"}
        batter_ids = [
            int(p["person"]["id"])
            for p in roster
            if p.get("position", {}).get("abbreviation") in _BATTER_POS
        ]
        for b_id in batter_ids[:_MAX_BATTER_CALLS]:
            raw = self._batting_stats(b_id, as_of)
            if not raw:
                continue
            ab = _safe_float(raw.get("atBats"), 0.0)
            if ab < _MIN_AB_FOR_BATTER:
                continue
            obp = _safe_float(raw.get("obp"), 0.310)
            slg = _safe_float(raw.get("slg"), 0.400)
            avg = _safe_float(raw.get("avg"), 0.250)
            so = _safe_float(raw.get("strikeOuts"), 0.0)
            out.append(PlayerStatDTO(
                ext_id=str(b_id),
                name=f"player_{b_id}",
                team_code=team_code,
                position="B",
                stat_date=stat_dt,
                stats={
                    "obp_30d": obp,
                    "iso_30d": round(slg - avg, 4),
                    "k_pct_30d": round(so / ab, 4) if ab > 0 else 0.22,
                },
                source="mlb_statsapi",
            ))

        log.info(
            "player_stats_fetched",
            team_code=team_code,
            as_of=as_of.isoformat(),
            sp=bool(sp_id),
            bullpen=bool(bp_eras),
            batters=len([p for p in out if p.position == "B"]),
        )
        return out

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Iterable

from sbx.core.logging import get_logger
from sbx.providers._http import get_json
from sbx.schemas import GameDTO, GameResultDTO, OddsQuoteDTO

log = get_logger(__name__)
_BASE = "https://api.the-odds-api.com/v4/sports"


# Per-sport configuration: OddsAPI sport-key, our sport label, markets to request,
# and how OddsAPI's "spreads" market label should be stored locally.
SPORT_CONFIGS: dict[str, dict] = {
    "MLB":    {"key": "baseball_mlb",            "markets": "h2h,spreads,totals", "spread_name": "runline"},
    "NBA":    {"key": "basketball_nba",          "markets": "h2h,spreads,totals", "spread_name": "spread"},
    "UFC":    {"key": "mma_mixed_martial_arts",  "markets": "h2h,totals",         "spread_name": "spread"},
    # Tennis is per-tournament; handled by TennisOddsApiProvider below.
}


# OddsAPI reports MLB teams by full name ("New York Yankees"), while our MLB
# schedule (sourced from MLB StatsAPI, see sbx.providers.mlb_statsapi) keys
# games by the StatsAPI team abbreviation ("NYY") — the same abbreviations
# used throughout sbx.features.mlb_park / mlb_schedule. Without this table,
# naive 3-char prefix matching against the abbreviation mismatched roughly
# half the league (any team whose full name doesn't start with its
# abbreviation, e.g. every "New York ..." / "Los Angeles ..." / "Chicago
# ..." pair) and could cross-assign same-city matchups (Yankees vs Mets,
# Dodgers vs Angels, Cubs vs White Sox).
_MLB_ODDS_API_TEAM_ABBR: dict[str, str] = {
    "Arizona Diamondbacks": "ARI",
    "Atlanta Braves": "ATL",
    "Baltimore Orioles": "BAL",
    "Boston Red Sox": "BOS",
    "Chicago Cubs": "CHC",
    "Chicago White Sox": "CHW",
    "Cincinnati Reds": "CIN",
    "Cleveland Guardians": "CLE",
    "Colorado Rockies": "COL",
    "Detroit Tigers": "DET",
    "Houston Astros": "HOU",
    "Kansas City Royals": "KCR",
    "Los Angeles Angels": "LAA",
    "Los Angeles Dodgers": "LAD",
    "Miami Marlins": "MIA",
    "Milwaukee Brewers": "MIL",
    "Minnesota Twins": "MIN",
    "New York Mets": "NYM",
    "New York Yankees": "NYY",
    "Athletics": "ATH",
    "Philadelphia Phillies": "PHI",
    "Pittsburgh Pirates": "PIT",
    "San Diego Padres": "SDP",
    "San Francisco Giants": "SFG",
    "Seattle Mariners": "SEA",
    "St. Louis Cardinals": "STL",
    "Tampa Bay Rays": "TB",
    "Texas Rangers": "TEX",
    "Toronto Blue Jays": "TOR",
    "Washington Nationals": "WSH",
}


def _ext_id_for(sport: str, event_id: str) -> str:
    return f"{sport}-{event_id}"


def _normalize_team(name: str) -> str:
    return (name or "").strip()


def _classify_side(name: str, home: str, away: str) -> str | None:
    """Classify an h2h/spreads outcome's side by exact equality.

    OddsAPI's outcome `name` field is always exactly equal to the event's own
    `home_team` / `away_team` string (never an abbreviation or prefix), so
    exact equality is both correct and safer than prefix matching — prefix
    matching can mis-assign same-city or same-prefix teams (e.g. "New York
    Yankees" vs "New York Mets"). Returns None if the outcome name matches
    neither side (caller should skip it).
    """
    if name == home:
        return "home"
    if name == away:
        return "away"
    return None


def _parse_event_to_game(sport: str, event: dict) -> GameDTO | None:
    try:
        ext = _ext_id_for(sport, event["id"])
        home = _normalize_team(event["home_team"])
        away = _normalize_team(event["away_team"])
        if not home or not away:
            return None
        start = datetime.fromisoformat(event["commence_time"].replace("Z", "+00:00"))
        return GameDTO(
            sport=sport,                 # type: ignore[arg-type]
            ext_id=ext,
            home_team=home,
            away_team=away,
            start_time_utc=start,
            status="scheduled",
            venue=None,
            source="odds_api",
            raw=None,
        )
    except (KeyError, ValueError) as e:
        log.warning("odds_api_event_parse_skip", error=str(e))
        return None


def _parse_event_to_quotes(
    sport: str, event: dict, *, spread_name: str, captured_at: datetime
) -> list[OddsQuoteDTO]:
    home = _normalize_team(event.get("home_team", ""))
    away = _normalize_team(event.get("away_team", ""))
    quotes: list[OddsQuoteDTO] = []
    for bk in event.get("bookmakers", []):
        book = bk.get("key", "unknown")
        for mk in bk.get("markets", []):
            mkey = mk.get("key")
            for oc in mk.get("outcomes", []):
                try:
                    price = int(oc.get("price", 0))
                except (TypeError, ValueError):
                    continue
                name = (oc.get("name") or "").strip()
                if mkey == "h2h":
                    side = _classify_side(name, home, away)
                    if side is None:
                        continue
                    quotes.append(OddsQuoteDTO(
                        market="moneyline", side=side, price_american=price,
                        book=book, captured_at_utc=captured_at,
                    ))
                elif mkey == "spreads":
                    side = _classify_side(name, home, away)
                    if side is None:
                        continue
                    quotes.append(OddsQuoteDTO(
                        market=spread_name,  # type: ignore[arg-type]
                        side=side, line=oc.get("point"),
                        price_american=price, book=book, captured_at_utc=captured_at,
                    ))
                elif mkey == "totals":
                    side = "over" if name.lower() == "over" else "under"
                    quotes.append(OddsQuoteDTO(
                        market="total", side=side, line=oc.get("point"),
                        price_american=price, book=book, captured_at_utc=captured_at,
                    ))
    return quotes


def _fetch_events(sport_key: str, api_key: str, markets: str) -> list[dict]:
    if not api_key:
        return []
    url = f"{_BASE}/{sport_key}/odds"
    params = {
        "apiKey": api_key,
        "regions": "us",
        "markets": markets,
        "oddsFormat": "american",
    }
    try:
        return get_json(url, params=params, ttl=300) or []
    except Exception as e:
        log.warning("odds_api_fetch_failed", sport_key=sport_key, error=str(e))
        return []


class OddsApiProvider:
    """Fetches odds from OddsAPI for one configured sport."""

    def __init__(self, api_key: str, sport: str = "MLB") -> None:
        if sport not in SPORT_CONFIGS:
            raise ValueError(f"OddsApiProvider: unsupported sport {sport!r}")
        self.api_key = api_key
        self.sport = sport
        cfg = SPORT_CONFIGS[sport]
        self.sport_key: str = cfg["key"]
        self.markets: str = cfg["markets"]
        self.spread_name: str = cfg["spread_name"]

    def fetch_odds(self, games: list[GameDTO]) -> dict[str, list[OddsQuoteDTO]]:
        if not self.api_key or not games:
            return {}
        events = _fetch_events(self.sport_key, self.api_key, self.markets)
        captured = datetime.now(tz=timezone.utc)
        # Index our games by (home, away) prefix so we can match OddsAPI events.
        by_match: dict[tuple[str, str], str] = {}
        for g in games:
            if g.ext_id:
                by_match[(g.home_team.upper(), g.away_team.upper())] = g.ext_id
        out: dict[str, list[OddsQuoteDTO]] = {}
        for event in events:
            try:
                home = _normalize_team(event["home_team"])
                away = _normalize_team(event["away_team"])
            except KeyError:
                continue
            matched = None
            ev_ext = _ext_id_for(self.sport, event.get("id", ""))
            # Prefer exact ext_id match (works when schedule was also derived from OddsAPI).
            for ext in by_match.values():
                if ext == ev_ext:
                    matched = ext
                    break
            if not matched and self.sport == "MLB":
                # MLB schedule comes from MLB StatsAPI (abbreviation-keyed, e.g.
                # "NYY") while OddsAPI reports full names ("New York Yankees") —
                # translate via the explicit mapping instead of prefix-matching,
                # which mismatched about half the league and could cross-assign
                # same-city matchups.
                home_abbr = _MLB_ODDS_API_TEAM_ABBR.get(home)
                away_abbr = _MLB_ODDS_API_TEAM_ABBR.get(away)
                if home_abbr and away_abbr:
                    matched = by_match.get((home_abbr, away_abbr))
            if not matched:
                # Fall back to prefix match on team names (used when schedule came from a different provider, e.g. non-MLB sports).
                for (hcode, acode), ext in by_match.items():
                    if home.upper().startswith(hcode[:3]) and away.upper().startswith(acode[:3]):
                        matched = ext
                        break
            if not matched:
                continue
            quotes = _parse_event_to_quotes(
                self.sport, event, spread_name=self.spread_name, captured_at=captured,
            )
            if quotes:
                out[matched] = quotes
        return out


class OddsApiScheduleProvider:
    """Derives a schedule from OddsAPI's events listing for a single sport.

    Used for sports without a richer free schedule API (e.g. NBA, UFC).
    The sport key passed to OddsAPI is parameterized via SPORT_CONFIGS.
    """

    def __init__(self, api_key: str, sport: str) -> None:
        if sport not in SPORT_CONFIGS:
            raise ValueError(f"OddsApiScheduleProvider: unsupported sport {sport!r}")
        self.api_key = api_key
        self.sport = sport
        cfg = SPORT_CONFIGS[sport]
        self.sport_key: str = cfg["key"]
        self.markets: str = cfg["markets"]

    def fetch_schedule(self, on_date) -> list[GameDTO]:
        if not self.api_key:
            return []
        events = _fetch_events(self.sport_key, self.api_key, self.markets)
        out: list[GameDTO] = []
        for event in events:
            game = _parse_event_to_game(self.sport, event)
            if not game:
                continue
            # UFC main cards start ~10pm ET = 02-03 UTC the next day;
            # allow next-day UTC times for the same local-date card.
            if self.sport == "UFC":
                if game.start_time_utc.date() not in (on_date, on_date + timedelta(days=1)):
                    continue
            else:
                if game.start_time_utc.date() != on_date:
                    continue
            out.append(game)
        return out

    def fetch_upcoming_schedule(self, from_date: date, window_days: int = 7) -> list[GameDTO]:
        """Return all events starting between from_date and from_date + window_days."""
        if not self.api_key:
            return []
        events = _fetch_events(self.sport_key, self.api_key, self.markets)
        cutoff = from_date + timedelta(days=window_days)
        out: list[GameDTO] = []
        for event in events:
            game = _parse_event_to_game(self.sport, event)
            if not game:
                continue
            gd = game.start_time_utc.date()
            if gd < from_date or gd > cutoff:
                continue
            out.append(game)
        return out


class TennisOddsApiProvider:
    """Aggregates Tennis odds across all currently active OddsAPI tournaments.

    Tennis on OddsAPI is per-tournament (sport_key like 'tennis_atp_madrid_open').
    On each call we discover active tennis sport keys from /v4/sports?all=false,
    then iterate.
    """

    def __init__(self, api_key: str) -> None:
        self.api_key = api_key
        self.sport = "Tennis"

    def _active_tennis_keys(self) -> list[str]:
        if not self.api_key:
            return []
        try:
            data = get_json(f"{_BASE}/", params={"apiKey": self.api_key, "all": "false"}, ttl=3600) or []
        except Exception as e:
            log.warning("odds_api_sports_list_failed", error=str(e))
            return []
        keys: list[str] = []
        for s in data:
            if s.get("group", "").lower() == "tennis" and s.get("active"):
                key = s.get("key")
                if isinstance(key, str):
                    keys.append(key)
        return keys

    def _fetch_all_events(self) -> list[tuple[str, dict]]:
        events: list[tuple[str, dict]] = []
        for key in self._active_tennis_keys():
            for ev in _fetch_events(key, self.api_key, "h2h"):
                events.append((key, ev))
        return events

    def fetch_schedule(self, on_date) -> list[GameDTO]:
        events = self._fetch_all_events()
        out: list[GameDTO] = []
        for _, ev in events:
            game = _parse_event_to_game("Tennis", ev)
            if not game:
                continue
            if game.start_time_utc.date() != on_date:
                continue
            out.append(game)
        return out

    def fetch_odds(self, games: list[GameDTO]) -> dict[str, list[OddsQuoteDTO]]:
        if not self.api_key or not games:
            return {}
        events = self._fetch_all_events()
        captured = datetime.now(tz=timezone.utc)
        wanted: set[str] = {g.ext_id for g in games if g.ext_id}
        out: dict[str, list[OddsQuoteDTO]] = {}
        for _, ev in events:
            ev_ext = _ext_id_for("Tennis", ev.get("id", ""))
            if ev_ext not in wanted:
                continue
            quotes = _parse_event_to_quotes(
                "Tennis", ev, spread_name="spread", captured_at=captured,
            )
            if quotes:
                out[ev_ext] = quotes
        return out


def _fetch_scores(sport_key: str, api_key: str, days_from: int = 3) -> list[dict]:
    if not api_key:
        return []
    url = f"{_BASE}/{sport_key}/scores/"
    params = {"apiKey": api_key, "daysFrom": days_from}
    try:
        return get_json(url, params=params, ttl=120) or []
    except Exception as e:
        log.warning("odds_api_scores_failed", sport_key=sport_key, error=str(e))
        return []


def _parse_event_to_result(sport: str, event: dict) -> GameResultDTO | None:
    if not event.get("completed"):
        return None
    scores = event.get("scores")
    if not scores or len(scores) < 2:
        return None
    home_name = _normalize_team(event.get("home_team", ""))
    away_name = _normalize_team(event.get("away_team", ""))
    if not home_name or not away_name:
        return None
    home_score: int | None = None
    away_score: int | None = None
    for s in scores:
        try:
            v = int(s.get("score"))
        except (TypeError, ValueError):
            continue
        n = _normalize_team(s.get("name", ""))
        if n == home_name:
            home_score = v
        elif n == away_name:
            away_score = v
    if home_score is None or away_score is None:
        return None
    return GameResultDTO(
        ext_id=_ext_id_for(sport, event.get("id", "")),
        home_score=home_score,
        away_score=away_score,
        status="final",
        source="odds_api",
    )


class OddsApiResultsProvider:
    """Fetches recently-completed scores from OddsAPI for one sport.

    Uses /v4/sports/{key}/scores/?daysFrom=3 — covers any event finished within
    the past three days, regardless of which day this provider runs. Useful for
    grading recs even if the morning task is delayed.
    """

    def __init__(self, api_key: str, sport: str) -> None:
        if sport not in SPORT_CONFIGS:
            raise ValueError(f"OddsApiResultsProvider: unsupported sport {sport!r}")
        self.api_key = api_key
        self.sport = sport
        self.sport_key: str = SPORT_CONFIGS[sport]["key"]

    def fetch_results(self, on_date: date) -> list[GameResultDTO]:
        if not self.api_key:
            return []
        events = _fetch_scores(self.sport_key, self.api_key)
        out: list[GameResultDTO] = []
        for ev in events:
            try:
                ct = datetime.fromisoformat(ev["commence_time"].replace("Z", "+00:00"))
            except (KeyError, ValueError):
                continue
            if ct.date() != on_date:
                continue
            r = _parse_event_to_result(self.sport, ev)
            if r is not None:
                out.append(r)
        return out


class TennisOddsApiResultsProvider:
    """Aggregates Tennis results across all currently active OddsAPI tournaments."""

    def __init__(self, api_key: str) -> None:
        self.api_key = api_key
        self.sport = "Tennis"

    def _active_tennis_keys(self) -> list[str]:
        if not self.api_key:
            return []
        try:
            data = get_json(f"{_BASE}/", params={"apiKey": self.api_key, "all": "false"}, ttl=3600) or []
        except Exception as e:
            log.warning("odds_api_sports_list_failed", error=str(e))
            return []
        keys: list[str] = []
        for s in data:
            if s.get("group", "").lower() == "tennis" and s.get("active"):
                key = s.get("key")
                if isinstance(key, str):
                    keys.append(key)
        return keys

    def fetch_results(self, on_date: date) -> list[GameResultDTO]:
        out: list[GameResultDTO] = []
        for key in self._active_tennis_keys():
            for ev in _fetch_scores(key, self.api_key):
                try:
                    ct = datetime.fromisoformat(ev["commence_time"].replace("Z", "+00:00"))
                except (KeyError, ValueError):
                    continue
                if ct.date() != on_date:
                    continue
                r = _parse_event_to_result("Tennis", ev)
                if r is not None:
                    out.append(r)
        return out

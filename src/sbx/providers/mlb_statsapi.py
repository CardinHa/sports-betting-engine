from __future__ import annotations

from datetime import date, datetime

from sbx.core.logging import get_logger
from sbx.providers._http import get_json
from sbx.schemas import GameDTO, GameResultDTO

log = get_logger(__name__)
_SCHEDULE_URL = "https://statsapi.mlb.com/api/v1/schedule"


class MlbStatsApiScheduleProvider:
    def fetch_schedule(self, on_date: date) -> list[GameDTO]:
        params = {"sportId": 1, "date": on_date.isoformat(), "hydrate": "team"}
        data = get_json(_SCHEDULE_URL, params=params, ttl=900)
        out: list[GameDTO] = []
        for day in data.get("dates", []):
            for g in day.get("games", []):
                try:
                    start = datetime.fromisoformat(g["gameDate"].replace("Z", "+00:00"))
                    home = g["teams"]["home"]["team"]["abbreviation"]
                    away = g["teams"]["away"]["team"]["abbreviation"]
                    out.append(GameDTO(
                        sport="MLB",
                        ext_id=f"MLB-{g['gamePk']}",
                        home_team=home, away_team=away,
                        start_time_utc=start,
                        venue=g.get("venue", {}).get("name"),
                        status=g.get("status", {}).get("abstractGameState", "scheduled").lower(),
                        source="mlb_statsapi",
                        raw=None,
                    ))
                except (KeyError, ValueError) as e:
                    log.warning("skip_malformed_mlb_game", error=str(e))
        return out


class MlbStatsApiResultsProvider:
    def fetch_results(self, on_date: date) -> list[GameResultDTO]:
        params = {"sportId": 1, "date": on_date.isoformat(), "hydrate": "team,linescore"}
        data = get_json(_SCHEDULE_URL, params=params, ttl=900)
        out: list[GameResultDTO] = []
        for day in data.get("dates", []):
            for g in day.get("games", []):
                detailed = g.get("status", {}).get("detailedState", "")
                if detailed == "Postponed":
                    out.append(GameResultDTO(
                        ext_id=f"MLB-{g['gamePk']}",
                        home_score=0,
                        away_score=0,
                        status="postponed",
                        source="mlb_statsapi",
                    ))
                    continue
                if g.get("status", {}).get("abstractGameState") != "Final":
                    continue
                try:
                    teams = g["linescore"]["teams"]
                    home_runs = int(teams["home"]["runs"])
                    away_runs = int(teams["away"]["runs"])
                except (KeyError, TypeError, ValueError) as e:
                    log.warning("skip_unscored_final", gamePk=g.get("gamePk"), error=str(e))
                    continue
                out.append(GameResultDTO(
                    ext_id=f"MLB-{g['gamePk']}",
                    home_score=home_runs,
                    away_score=away_runs,
                    status="final",
                    source="mlb_statsapi",
                ))
        return out

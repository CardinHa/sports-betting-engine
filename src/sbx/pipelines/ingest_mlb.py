from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from sbx.core.logging import get_logger
from sbx.data.db import migrate, session_scope
from sbx.data.repo import upsert_game, upsert_odds, upsert_team
from sbx.providers.base import OddsProvider, ScheduleProvider, provider_registry

log = get_logger(__name__)


@dataclass
class IngestResult:
    games_stored: int = 0
    odds_stored: int = 0
    errors: list[str] = field(default_factory=list)


def ingest_sport_day(sport: str, on_date: date) -> IngestResult:
    """Ingest schedule + odds for any registered sport on the given date."""
    migrate()
    result = IngestResult()
    sched_prov = provider_registry.get("schedule", sport)
    assert isinstance(sched_prov, ScheduleProvider)
    games = sched_prov.fetch_schedule(on_date)
    log.info("ingest_schedule", sport=sport, date=on_date.isoformat(), count=len(games))

    odds_prov = provider_registry.get("odds", sport)
    assert isinstance(odds_prov, OddsProvider)
    odds_map = odds_prov.fetch_odds(games)

    with session_scope() as s:
        team_codes: set[str] = set()
        for g in games:
            for code in (g.home_team, g.away_team):
                if code not in team_codes:
                    upsert_team(s, code=code, league=sport, name=code)
                    team_codes.add(code)
            db_game = upsert_game(
                s,
                sport=g.sport,
                ext_id=g.ext_id,
                home_team=g.home_team,
                away_team=g.away_team,
                start_time_utc=g.start_time_utc,
                status=g.status,
                venue=g.venue,
                source=g.source,
                raw=g.raw,
            )
            result.games_stored += 1
            for quote in odds_map.get(g.ext_id or "", []):
                upsert_odds(
                    s,
                    game_id=db_game.id,
                    market=quote.market,
                    side=quote.side,
                    line=quote.line,
                    price_american=quote.price_american,
                    book=quote.book,
                    captured_at_utc=quote.captured_at_utc,
                )
                result.odds_stored += 1
    log.info("ingest_complete", sport=sport, games=result.games_stored, odds=result.odds_stored)
    return result


def ingest_mlb_day(on_date: date) -> IngestResult:
    """Backward-compatible wrapper for MLB callers."""
    return ingest_sport_day("MLB", on_date)

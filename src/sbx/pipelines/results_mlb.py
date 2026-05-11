from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone

from sbx.core.errors import ProviderError
from sbx.core.logging import get_logger
from sbx.data.db import migrate, session_scope
from sbx.data.repo import get_game_by_ext_id, get_game_by_teams_and_date, upsert_actual_result
from sbx.providers.base import ResultsProvider, provider_registry

log = get_logger(__name__)


@dataclass
class ResultsIngestResult:
    results_stored: int = 0
    games_not_found: int = 0
    errors: list[str] = field(default_factory=list)


def ingest_results_for_sport(sport: str, on_date: date) -> ResultsIngestResult:
    migrate()
    result = ResultsIngestResult()
    try:
        prov = provider_registry.get("results", sport)
    except ProviderError:
        log.info("results_no_provider", sport=sport)
        return result
    assert isinstance(prov, ResultsProvider)
    game_results = prov.fetch_results(on_date)
    log.info("results_fetched", sport=sport, date=on_date.isoformat(), count=len(game_results))

    now = datetime.now(tz=timezone.utc)
    with session_scope() as s:
        for gr in game_results:
            game = get_game_by_ext_id(s, gr.ext_id)
            if game is None and gr.home_team and gr.away_team:
                game = get_game_by_teams_and_date(
                    s,
                    sport=sport,
                    home_team=gr.home_team,
                    away_team=gr.away_team,
                    on_date=on_date,
                )
                if game is not None:
                    log.info("results_fallback_match", ext_id=gr.ext_id, game_id=game.id)
                    game.ext_id = gr.ext_id
                    s.flush()
            if game is None:
                result.games_not_found += 1
                continue
            upsert_actual_result(
                s,
                game_id=game.id,
                home_score=gr.home_score,
                away_score=gr.away_score,
                status=gr.status,
                settled_at_utc=now,
                source=gr.source,
                innings_played=gr.innings_played,
            )
            result.results_stored += 1

    log.info("results_ingested", sport=sport, stored=result.results_stored, not_found=result.games_not_found)
    return result


def ingest_results_mlb(on_date: date) -> ResultsIngestResult:
    return ingest_results_for_sport("MLB", on_date)

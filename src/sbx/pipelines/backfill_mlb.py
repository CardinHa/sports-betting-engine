"""Historical backfill pipeline for MLB games.

Walks a date range, ingests schedule + results from MLB StatsAPI, builds
features using the Phase-1 player provider, and stores them in the DB.

OddsAPI odds are not available for historical dates, so odds storage is
skipped — training uses fair model probabilities and game outcomes only.

Idempotency: a date is considered fully backfilled when every game in the
DB for that date already has at least one Feature row.  Passing --from /
--to for a range that was already done is a no-op except for a quick DB
check per date.
"""
from __future__ import annotations

import signal
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Iterator

from sqlalchemy import delete, func, select

from sbx.core.logging import get_logger
from sbx.data.db import migrate, session_scope
from sbx.data.repo import get_game_by_ext_id, list_games_for_date, upsert_actual_result, upsert_game, upsert_team
from sbx.data.schema import ActualResult, Feature, Game
from sbx.features.pipeline import build_features
from sbx.providers.base import ResultsProvider, ScheduleProvider, provider_registry
from sbx.schemas import GameDTO

log = get_logger(__name__)

# Stop-flag set by SIGINT so we can checkpoint cleanly.
_stop_requested = False


def _handle_sigint(signum, frame):
    global _stop_requested
    _stop_requested = True
    log.warning("backfill_sigint_received", msg="completing current date then stopping")


@dataclass
class BackfillResult:
    dates_processed: int = 0
    dates_skipped: int = 0
    games_processed: int = 0
    features_stored: int = 0
    errors: list[str] = field(default_factory=list)


def _date_range(from_date: date, to_date: date) -> Iterator[date]:
    d = from_date
    while d <= to_date:
        yield d
        d += timedelta(days=1)


def _is_date_fully_backfilled(game_ids: list[int]) -> bool:
    """True if every game_id already has at least one Feature row."""
    if not game_ids:
        return True
    with session_scope() as s:
        covered = s.scalar(
            select(func.count(func.distinct(Feature.game_id))).where(
                Feature.game_id.in_(game_ids)
            )
        )
    return (covered or 0) >= len(game_ids)


def _upsert_features(game_id: int, features: dict[str, float]) -> int:
    """Atomically replace all feature rows for a game. Returns count stored."""
    now = datetime.now(tz=timezone.utc)
    with session_scope() as s:
        s.execute(delete(Feature).where(Feature.game_id == game_id))
        for key, val in features.items():
            s.add(Feature(game_id=game_id, feature_key=key, feature_value=val, computed_at_utc=now))
    return len(features)


def backfill_mlb_range(date_from: date, date_to: date) -> BackfillResult:
    """Backfill MLB schedule, results, and features for a date range."""
    global _stop_requested
    _stop_requested = False
    signal.signal(signal.SIGINT, _handle_sigint)

    migrate()
    result = BackfillResult()

    sched_prov = provider_registry.get("schedule", "MLB")
    assert isinstance(sched_prov, ScheduleProvider)
    results_prov = provider_registry.get("results", "MLB")
    assert isinstance(results_prov, ResultsProvider)

    for d in _date_range(date_from, date_to):
        if _stop_requested:
            log.info("backfill_stopped_by_user", date=d.isoformat())
            break

        log.info("backfill_date_start", date=d.isoformat())

        # --- 1. Ingest schedule for the date ---
        try:
            games_dto = sched_prov.fetch_schedule(d)
        except Exception as e:
            msg = f"{d}: schedule fetch failed: {e}"
            log.error("backfill_schedule_error", date=d.isoformat(), error=str(e))
            result.errors.append(msg)
            continue

        if not games_dto:
            log.info("backfill_no_games", date=d.isoformat())
            result.dates_skipped += 1
            continue

        # Persist teams and games; get DB game objects back.
        db_game_ids: list[int] = []
        game_id_to_dto: dict[int, GameDTO] = {}
        with session_scope() as s:
            team_codes: set[str] = set()
            for g in games_dto:
                for code in (g.home_team, g.away_team):
                    if code not in team_codes:
                        upsert_team(s, code=code, league="MLB", name=code)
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
                db_game_ids.append(db_game.id)
                game_id_to_dto[db_game.id] = g

        # --- 2. Check idempotency ---
        if _is_date_fully_backfilled(db_game_ids):
            log.info("backfill_date_already_done", date=d.isoformat(), games=len(db_game_ids))
            result.dates_skipped += 1
            continue

        # --- 3. Ingest results (scores) ---
        try:
            game_results = results_prov.fetch_results(d)
        except Exception as e:
            log.warning("backfill_results_error", date=d.isoformat(), error=str(e))
            game_results = []

        now = datetime.now(tz=timezone.utc)
        with session_scope() as s:
            for gr in game_results:
                game = get_game_by_ext_id(s, gr.ext_id)
                if game is None:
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

        # --- 4. Build and store features ---
        for game_id, game_dto in game_id_to_dto.items():
            as_of = game_dto.start_time_utc.date()
            try:
                feature_set = build_features(game_dto, odds_map={}, as_of=as_of, game_db_id=game_id)
                stored = _upsert_features(game_id, feature_set.features)
                result.features_stored += stored
                result.games_processed += 1
                log.debug(
                    "backfill_game_done",
                    game_id=game_id,
                    home=game_dto.home_team,
                    away=game_dto.away_team,
                    as_of=as_of.isoformat(),
                    features=stored,
                )
            except Exception as e:
                msg = f"game_id={game_id} {game_dto.away_team}@{game_dto.home_team} {as_of}: {e}"
                log.error("backfill_game_error", game_id=game_id, error=str(e))
                result.errors.append(msg)

        result.dates_processed += 1
        log.info(
            "backfill_date_done",
            date=d.isoformat(),
            games=len(db_game_ids),
            features=result.features_stored,
        )

    signal.signal(signal.SIGINT, signal.SIG_DFL)
    return result

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

from sqlalchemy import select

from sbx.data.db import session_scope
from sbx.data.schema import ActualResult, Game, Recommendation
from sbx.evaluation.outcome import determine_outcome


@dataclass
class GradeResult:
    total: int = 0
    hits: int = 0
    misses: int = 0
    pushes: int = 0
    voids: int = 0


def grade_recommendations(date_from: date, date_to: date) -> GradeResult:
    result = GradeResult()
    start = datetime(date_from.year, date_from.month, date_from.day, tzinfo=timezone.utc)
    end = datetime(date_to.year, date_to.month, date_to.day, tzinfo=timezone.utc) + timedelta(days=1)
    now = datetime.now(tz=timezone.utc)

    with session_scope() as s:
        stmt = (
            select(Recommendation, ActualResult)
            .join(Game, Recommendation.game_id == Game.id)
            .join(ActualResult, Game.id == ActualResult.game_id)
            .where(Game.start_time_utc >= start)
            .where(Game.start_time_utc < end)
            .where(Recommendation.result.is_(None))
        )
        rows = list(s.execute(stmt))

        for rec, actual in rows:
            outcome = determine_outcome(
                rec.market, rec.side, rec.line,
                actual.home_score, actual.away_score, actual.status,
            )
            rec.result = outcome
            rec.graded_at_utc = now

            if rec.status == "proposed":
                if outcome == "hit":
                    rec.realized_units = rec.suggested_units
                elif outcome == "miss":
                    rec.realized_units = -rec.suggested_units
                else:
                    rec.realized_units = 0.0
                rec.status = "settled"
            else:
                rec.realized_units = 0.0

            result.total += 1
            if outcome == "hit":
                result.hits += 1
            elif outcome == "miss":
                result.misses += 1
            elif outcome == "push":
                result.pushes += 1
            else:
                result.voids += 1

    return result

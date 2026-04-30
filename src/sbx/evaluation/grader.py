from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

from sqlalchemy import select

from sbx.data.db import session_scope
from sbx.data.schema import ActualResult, Game, Recommendation
from sbx.edge.odds import american_to_decimal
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
        # Pick up ungraded recs AND previously-voided recs whose game has
        # since gone final (postponed games that were rescheduled and played).
        stmt = (
            select(Recommendation, ActualResult)
            .join(Game, Recommendation.game_id == Game.id)
            .join(ActualResult, Game.id == ActualResult.game_id)
            .where(Game.start_time_utc >= start)
            .where(Game.start_time_utc < end)
            .where(
                (Recommendation.result.is_(None))
                | ((Recommendation.result == "void") & (ActualResult.status == "final"))
            )
        )
        rows = list(s.execute(stmt))

        for rec, actual in rows:
            outcome = determine_outcome(
                rec.market, rec.side, rec.line,
                actual.home_score, actual.away_score, actual.status,
                innings_played=actual.innings_played,
            )
            rec.result = outcome
            rec.graded_at_utc = now

            # Update realized_units if rec was originally proposed (now or previously
            # settled). Rejected recs always stay at 0 — we track them for the
            # "would-have" counterfactual but don't book P/L.
            # Hit payout uses decimal odds: profit = stake * (decimal - 1).
            if rec.status in ("proposed", "settled"):
                if outcome == "hit":
                    decimal_odds = american_to_decimal(rec.price_american)
                    rec.realized_units = round(rec.suggested_units * (decimal_odds - 1.0), 4)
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

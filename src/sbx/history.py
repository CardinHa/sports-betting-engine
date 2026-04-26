from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import select

from sbx.data.db import session_scope
from sbx.data.schema import ActualResult, Recommendation
from sbx.evaluation.outcome import determine_outcome


@dataclass(frozen=True)
class HitRate:
    total: int
    hits: int
    rate: float


def hit_rate_for_market(
    market: str,
    side: str,
    sport: str = "MLB",
    team_code: str | None = None,
    last_n: int | None = None,
) -> HitRate:
    with session_scope() as s:
        stmt = (
            select(Recommendation, ActualResult)
            .join(ActualResult, Recommendation.game_id == ActualResult.game_id)
            .where(Recommendation.sport == sport)
            .where(Recommendation.market == market)
            .where(Recommendation.side == side)
            .where(Recommendation.status == "settled")
        )
        rows = list(s.execute(stmt))
        if last_n:
            rows = rows[-last_n:]
        if not rows:
            return HitRate(total=0, hits=0, rate=0.0)
        hits = 0
        for rec, res in rows:
            outcome = determine_outcome(
                rec.market, rec.side, rec.line,
                res.home_score, res.away_score, res.status,
            )
            if outcome == "hit":
                hits += 1
        return HitRate(total=len(rows), hits=hits, rate=hits / len(rows))

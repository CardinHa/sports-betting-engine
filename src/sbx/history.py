from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import select

from sbx.data.db import session_scope
from sbx.data.schema import ActualResult, Recommendation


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
            if _did_hit(rec, res):
                hits += 1
        return HitRate(total=len(rows), hits=hits, rate=hits / len(rows))


def _did_hit(rec: Recommendation, res: ActualResult) -> bool:
    if rec.market == "moneyline":
        diff = res.home_score - res.away_score
        if rec.side == "home":
            return diff > 0
        return diff < 0
    elif rec.market == "runline":
        diff = res.home_score - res.away_score
        line = rec.line or -1.5
        if rec.side == "home":
            return diff + line > 0
        return -(diff) + abs(line) > 0
    elif rec.market == "total":
        total = res.home_score + res.away_score
        line = rec.line or 8.5
        if rec.side == "over":
            return total > line
        return total < line
    return False

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import select

from sbx.data.db import session_scope
from sbx.data.schema import Recommendation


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
            select(Recommendation)
            .where(Recommendation.sport == sport)
            .where(Recommendation.market == market)
            .where(Recommendation.side == side)
            .where(Recommendation.status == "settled")
            # Only count recs with a definitive outcome — skip voids (shortened
            # games, postponements) so they don't distort the hit rate.
            .where(Recommendation.result.in_(["hit", "miss", "push"]))
        )
        rows = list(s.scalars(stmt))
        if last_n:
            rows = rows[-last_n:]
        if not rows:
            return HitRate(total=0, hits=0, rate=0.0)
        hits = sum(1 for r in rows if r.result == "hit")
        total = len(rows)
        # Bayesian shrinkage toward 0.5 with pseudo-count k=10 to reduce noise
        # when sample size is below ~50. At n=50 the shrinkage is only ~17%.
        k = 10
        shrunk_rate = (hits + k * 0.5) / (total + k)
        return HitRate(total=total, hits=hits, rate=shrunk_rate)

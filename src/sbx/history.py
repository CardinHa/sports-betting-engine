from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from sbx.data.db import session_scope
from sbx.data.schema import Recommendation


@dataclass(frozen=True)
class HitRate:
    total: int
    hits: int
    rate: float


def _hit_rate_query(
    s: Session,
    *,
    market: str,
    side: str,
    sport: str,
    last_n: int | None,
) -> HitRate:
    stmt = (
        select(Recommendation)
        .where(Recommendation.sport == sport)
        .where(Recommendation.market == market)
        .where(Recommendation.side == side)
        .where(Recommendation.status == "settled")
        # Only count recs with a definitive outcome — skip voids (shortened
        # games, postponements) so they don't distort the hit rate.
        .where(Recommendation.result.in_(["hit", "miss", "push"]))
        # Most-recently-graded first so `last_n` means "last N graded", not
        # an arbitrary DB-order slice.
        .order_by(Recommendation.graded_at_utc.desc())
    )
    if last_n:
        stmt = stmt.limit(last_n)
    rows = list(s.scalars(stmt))
    if not rows:
        return HitRate(total=0, hits=0, rate=0.0)
    hits = sum(1 for r in rows if r.result == "hit")
    total = len(rows)
    # Bayesian shrinkage toward 0.5 with pseudo-count k=10 to reduce noise
    # when sample size is below ~50. At n=50 the shrinkage is only ~17%.
    k = 10
    shrunk_rate = (hits + k * 0.5) / (total + k)
    return HitRate(total=total, hits=hits, rate=shrunk_rate)


def hit_rate_for_market(
    market: str,
    side: str,
    sport: str = "MLB",
    team_code: str | None = None,
    last_n: int | None = None,
    session: Session | None = None,
) -> HitRate:
    """Return the (Bayesian-shrunk) hit rate for the last `last_n` *graded*
    recs in (sport, market, side), most-recently-graded first.

    Pass an existing `session` to reuse the caller's DB session (e.g. inside
    a recommend pipeline that already holds one open) instead of opening a
    new one per call — this function can be invoked dozens of times in a
    single recommend run.
    """
    if session is not None:
        return _hit_rate_query(session, market=market, side=side, sport=sport, last_n=last_n)
    with session_scope() as s:
        return _hit_rate_query(s, market=market, side=side, sport=sport, last_n=last_n)

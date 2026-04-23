from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from sbx.data.schema import ActualResult, Game, Odds, Parlay, ParlayLeg, Recommendation, Team


def upsert_team(session: Session, *, code: str, league: str, name: str, venue: str | None = None) -> Team:
    t = session.get(Team, code)
    if t is None:
        t = Team(code=code, league=league, name=name, venue=venue)
        session.add(t)
    else:
        t.league = league
        t.name = name
        if venue is not None:
            t.venue = venue
    session.flush()
    return t


def upsert_game(
    session: Session,
    *,
    sport: str,
    ext_id: str | None,
    home_team: str,
    away_team: str,
    start_time_utc: datetime,
    status: str = "scheduled",
    venue: str | None = None,
    source: str,
    raw: dict | None = None,
) -> Game:
    g: Game | None = None
    if ext_id:
        g = session.scalar(select(Game).where(Game.ext_id == ext_id))
    if g is None:
        g = Game(
            sport=sport,
            ext_id=ext_id,
            home_team=home_team,
            away_team=away_team,
            start_time_utc=start_time_utc,
            status=status,
            venue=venue,
            source=source,
            raw=raw,
        )
        session.add(g)
    else:
        g.home_team = home_team
        g.away_team = away_team
        g.start_time_utc = start_time_utc
        g.status = status
        g.venue = venue
        g.raw = raw
    session.flush()
    return g


def get_game_by_ext_id(session: Session, ext_id: str) -> Game | None:
    return session.scalar(select(Game).where(Game.ext_id == ext_id))


def list_games_for_date(session: Session, d: date, sport: str = "MLB") -> list[Game]:
    start = datetime(d.year, d.month, d.day, tzinfo=timezone.utc)
    end = start + timedelta(days=1)
    return list(session.scalars(
        select(Game).where(Game.sport == sport, Game.start_time_utc >= start, Game.start_time_utc < end)
        .order_by(Game.start_time_utc)
    ))


def upsert_odds(
    session: Session,
    *,
    game_id: int,
    market: str,
    side: str,
    price_american: int,
    book: str,
    captured_at_utc: datetime,
    line: float | None = None,
) -> Odds:
    o = Odds(
        game_id=game_id,
        market=market,
        side=side,
        line=line,
        price_american=price_american,
        book=book,
        captured_at_utc=captured_at_utc,
    )
    session.add(o)
    session.flush()
    return o


def latest_odds_for_game(session: Session, game_id: int, market: str, side: str, line: float | None = None) -> Odds | None:
    stmt = select(Odds).where(Odds.game_id == game_id, Odds.market == market, Odds.side == side)
    if line is not None:
        stmt = stmt.where(Odds.line == line)
    return session.scalar(stmt.order_by(Odds.captured_at_utc.desc()))


def upsert_actual_result(
    session: Session,
    *,
    game_id: int,
    home_score: int,
    away_score: int,
    status: str,
    settled_at_utc: datetime,
    source: str,
) -> ActualResult:
    existing = session.scalar(select(ActualResult).where(ActualResult.game_id == game_id))
    if existing is None:
        ar = ActualResult(
            game_id=game_id, home_score=home_score, away_score=away_score,
            status=status, settled_at_utc=settled_at_utc, source=source,
        )
        session.add(ar)
    else:
        existing.home_score = home_score
        existing.away_score = away_score
        existing.status = status
        existing.settled_at_utc = settled_at_utc
        existing.source = source
        ar = existing
    session.flush()
    return ar


def list_approved_recs_for_date(session: Session, on_date: date, sport: str = "MLB") -> list[Recommendation]:
    start = datetime.combine(on_date, time.min, tzinfo=timezone.utc)
    end = start + timedelta(days=1)
    return list(
        session.query(Recommendation)
        .join(Game, Recommendation.game_id == Game.id)
        .filter(
            Recommendation.sport == sport,
            Recommendation.status == "proposed",
            Game.start_time_utc >= start,
            Game.start_time_utc < end,
        )
        .all()
    )


def insert_parlay(
    session: Session,
    *,
    candidate,  # ParlayCandidate — avoid circular import
    suggested_units: float,
    suggested_stake: float,
    tier: str,
    model_version: str,
    created_at_utc: datetime,
) -> int:
    parlay = Parlay(
        sport="MLB",
        template=candidate.template,
        num_legs=candidate.num_legs,
        joint_prob=round(candidate.joint_prob, 6),
        market_joint_prob=round(candidate.market_joint_prob, 6),
        corr_adjustment=round(candidate.corr_adjustment, 6),
        payout_decimal=round(candidate.payout_decimal, 4),
        suggested_units=round(suggested_units, 4),
        suggested_stake=round(suggested_stake, 2),
        confidence=round(candidate.confidence, 2),
        tier=tier,
        status="proposed",
        model_version=model_version,
        created_at_utc=created_at_utc,
    )
    session.add(parlay)
    session.flush()
    for i, leg in enumerate(candidate.legs):
        session.add(ParlayLeg(
            parlay_id=parlay.id,
            recommendation_id=leg.recommendation_id,
            leg_order=i,
        ))
    session.flush()
    return parlay.id

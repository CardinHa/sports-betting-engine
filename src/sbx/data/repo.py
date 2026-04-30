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


def latest_odds_per_game(session: Session, game_ids: list[int]) -> dict[int, list[Odds]]:
    """For each game_id, return the most recent Odds row per (market, side, line).

    Used by recommend pipelines to compute on the freshest stored odds when
    the live provider can't be reached or temporarily drops a game.
    """
    if not game_ids:
        return {}
    rows = list(
        session.scalars(
            select(Odds)
            .where(Odds.game_id.in_(game_ids))
            .order_by(Odds.game_id, Odds.captured_at_utc.desc())
        )
    )
    out: dict[int, list[Odds]] = {gid: [] for gid in game_ids}
    seen: dict[int, set[tuple[str, str, float | None]]] = {gid: set() for gid in game_ids}
    for r in rows:
        key = (r.market, r.side, r.line)
        if key in seen[r.game_id]:
            continue
        seen[r.game_id].add(key)
        out[r.game_id].append(r)
    return out


def upsert_actual_result(
    session: Session,
    *,
    game_id: int,
    home_score: int,
    away_score: int,
    status: str,
    settled_at_utc: datetime,
    source: str,
    innings_played: float | None = None,
) -> ActualResult:
    existing = session.scalar(select(ActualResult).where(ActualResult.game_id == game_id))
    if existing is None:
        ar = ActualResult(
            game_id=game_id, home_score=home_score, away_score=away_score,
            status=status, settled_at_utc=settled_at_utc, source=source,
            innings_played=innings_played,
        )
        session.add(ar)
    else:
        existing.home_score = home_score
        existing.away_score = away_score
        existing.status = status
        existing.settled_at_utc = settled_at_utc
        existing.source = source
        existing.innings_played = innings_played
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


def delete_ungraded_recs_for_date(
    session: Session,
    *,
    on_date: date,
    sport: str,
    model_version: str,
) -> tuple[int, int]:
    """Delete ungraded recommendations for (date, sport, model_version) and any
    ungraded parlays whose legs reference them. Graded rows are preserved.

    Returns (parlays_deleted, recs_deleted).
    """
    start = datetime.combine(on_date, time.min, tzinfo=timezone.utc)
    end = start + timedelta(days=1)

    rec_ids = [
        rid for (rid,) in session.query(Recommendation.id)
        .join(Game, Recommendation.game_id == Game.id)
        .filter(
            Recommendation.sport == sport,
            Recommendation.model_version == model_version,
            Recommendation.result.is_(None),
            Game.start_time_utc >= start,
            Game.start_time_utc < end,
        )
        .all()
    ]
    if not rec_ids:
        return 0, 0

    parlay_ids = [
        pid for (pid,) in session.query(Parlay.id)
        .join(ParlayLeg, ParlayLeg.parlay_id == Parlay.id)
        .filter(
            ParlayLeg.recommendation_id.in_(rec_ids),
            Parlay.result.is_(None),
        )
        .distinct()
        .all()
    ]
    if parlay_ids:
        session.query(ParlayLeg).filter(ParlayLeg.parlay_id.in_(parlay_ids)).delete(
            synchronize_session=False
        )
        session.query(Parlay).filter(Parlay.id.in_(parlay_ids)).delete(
            synchronize_session=False
        )
        session.flush()

    session.query(Recommendation).filter(Recommendation.id.in_(rec_ids)).delete(
        synchronize_session=False
    )
    session.flush()
    return len(parlay_ids), len(rec_ids)


def delete_ungraded_parlays_for_date(
    session: Session,
    *,
    on_date: date,
    sport: str,
    model_version: str,
) -> int:
    """Delete ungraded parlays for (date, sport, model_version). Date is inferred
    via legs -> recs -> games. Cascades to legs."""
    start = datetime.combine(on_date, time.min, tzinfo=timezone.utc)
    end = start + timedelta(days=1)
    parlay_ids = [
        pid for (pid,) in session.query(Parlay.id)
        .join(ParlayLeg, ParlayLeg.parlay_id == Parlay.id)
        .join(Recommendation, ParlayLeg.recommendation_id == Recommendation.id)
        .join(Game, Recommendation.game_id == Game.id)
        .filter(
            Parlay.sport == sport,
            Parlay.model_version == model_version,
            Parlay.result.is_(None),
            Game.start_time_utc >= start,
            Game.start_time_utc < end,
        )
        .distinct()
        .all()
    ]
    if parlay_ids:
        session.query(ParlayLeg).filter(ParlayLeg.parlay_id.in_(parlay_ids)).delete(
            synchronize_session=False
        )
        session.query(Parlay).filter(Parlay.id.in_(parlay_ids)).delete(
            synchronize_session=False
        )
        session.flush()
    return len(parlay_ids)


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

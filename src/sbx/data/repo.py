from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from sbx.data.schema import ActualResult, Bout, BoutResult, BoutStats, Fighter, Game, Odds, Parlay, ParlayLeg, Recommendation, Team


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
        try:
            # Savepoint so a duplicate ext_id (e.g. rescheduled doubleheader)
            # only rolls back this one insert, not the whole transaction.
            with session.begin_nested():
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
                session.flush()
        except IntegrityError:
            # Savepoint rolled back; g was expunged — fetch the existing row.
            g = session.scalar(select(Game).where(Game.ext_id == ext_id))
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


def get_game_by_teams_and_date(
    session: Session,
    *,
    sport: str,
    home_team: str,
    away_team: str,
    on_date: date,
) -> Game | None:
    start = datetime(on_date.year, on_date.month, on_date.day, tzinfo=timezone.utc)
    end = start + timedelta(days=1)
    return session.scalar(
        select(Game).where(
            Game.sport == sport,
            Game.home_team == home_team,
            Game.away_team == away_team,
            Game.start_time_utc >= start,
            Game.start_time_utc < end,
        )
    )


def list_games_for_date(session: Session, d: date, sport: str = "MLB") -> list[Game]:
    start = datetime(d.year, d.month, d.day, tzinfo=timezone.utc)
    # UFC cards can run to 03:00 UTC the next day; extend the window by 36 hours
    end = start + timedelta(hours=36 if sport == "UFC" else 24)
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
        try:
            with session.begin_nested():
                ar = ActualResult(
                    game_id=game_id, home_score=home_score, away_score=away_score,
                    status=status, settled_at_utc=settled_at_utc, source=source,
                    innings_played=innings_played,
                )
                session.add(ar)
                session.flush()
        except IntegrityError:
            ar = session.scalar(select(ActualResult).where(ActualResult.game_id == game_id))
    else:
        existing.home_score = home_score
        existing.away_score = away_score
        existing.status = status
        existing.settled_at_utc = settled_at_utc
        existing.source = source
        existing.innings_played = innings_played
        session.flush()
        ar = existing
    return ar


# ---------------------------------------------------------------------------
# UFC repo helpers
# ---------------------------------------------------------------------------

def upsert_fighter(session: Session, *, ext_id: str, name: str, **kwargs) -> Fighter:
    f = session.scalar(select(Fighter).where(Fighter.ext_id == ext_id))
    if f is None:
        try:
            with session.begin_nested():
                f = Fighter(ext_id=ext_id, name=name, **kwargs)
                session.add(f)
                session.flush()
        except IntegrityError:
            f = session.scalar(select(Fighter).where(Fighter.ext_id == ext_id))
    else:
        f.name = name
        for k, v in kwargs.items():
            if v is not None:
                setattr(f, k, v)
        session.flush()
    return f


def upsert_bout(
    session: Session,
    *,
    ext_id: str,
    event_name: str,
    event_date: datetime,
    fighter_a_id: int,
    fighter_b_id: int,
    weight_class: str | None = None,
    scheduled_rounds: int = 3,
    is_title_fight: int = 0,
    status: str = "scheduled",
    source: str = "ufcstats",
) -> Bout:
    b = session.scalar(select(Bout).where(Bout.ext_id == ext_id))
    if b is None:
        try:
            with session.begin_nested():
                b = Bout(
                    ext_id=ext_id, event_name=event_name, event_date=event_date,
                    fighter_a_id=fighter_a_id, fighter_b_id=fighter_b_id,
                    weight_class=weight_class, scheduled_rounds=scheduled_rounds,
                    is_title_fight=is_title_fight, status=status, source=source,
                )
                session.add(b)
                session.flush()
        except IntegrityError:
            b = session.scalar(select(Bout).where(Bout.ext_id == ext_id))
    else:
        b.status = status
        b.event_date = event_date
        session.flush()
    return b


def upsert_bout_result(
    session: Session,
    *,
    bout_id: int,
    winner_id: int | None,
    method: str | None,
    end_round: int | None,
    end_time: str | None,
    source: str = "ufcstats",
) -> BoutResult:
    existing = session.scalar(select(BoutResult).where(BoutResult.bout_id == bout_id))
    if existing is None:
        try:
            with session.begin_nested():
                r = BoutResult(
                    bout_id=bout_id, winner_id=winner_id, method=method,
                    end_round=end_round, end_time=end_time, source=source,
                )
                session.add(r)
                session.flush()
        except IntegrityError:
            r = session.scalar(select(BoutResult).where(BoutResult.bout_id == bout_id))
    else:
        existing.winner_id = winner_id
        existing.method = method
        existing.end_round = end_round
        existing.end_time = end_time
        session.flush()
        r = existing
    return r


def upsert_bout_stats(
    session: Session,
    *,
    bout_id: int,
    fighter_id: int,
    **kwargs,
) -> BoutStats:
    existing = session.scalar(
        select(BoutStats).where(BoutStats.bout_id == bout_id, BoutStats.fighter_id == fighter_id)
    )
    if existing is None:
        try:
            with session.begin_nested():
                bs = BoutStats(bout_id=bout_id, fighter_id=fighter_id, **kwargs)
                session.add(bs)
                session.flush()
        except IntegrityError:
            bs = session.scalar(
                select(BoutStats).where(BoutStats.bout_id == bout_id, BoutStats.fighter_id == fighter_id)
            )
    else:
        for k, v in kwargs.items():
            setattr(existing, k, v)
        session.flush()
        bs = existing
    return bs


def get_fighter_by_ext_id(session: Session, ext_id: str) -> Fighter | None:
    return session.scalar(select(Fighter).where(Fighter.ext_id == ext_id))


def get_bout_by_ext_id(session: Session, ext_id: str) -> Bout | None:
    return session.scalar(select(Bout).where(Bout.ext_id == ext_id))


def list_fighter_bouts(session: Session, fighter_id: int, before: datetime) -> list[Bout]:
    """Return all completed bouts for a fighter before a given datetime, newest first."""
    return list(session.scalars(
        select(Bout)
        .where(
            ((Bout.fighter_a_id == fighter_id) | (Bout.fighter_b_id == fighter_id)),
            Bout.event_date < before,
            Bout.status == "completed",
        )
        .order_by(Bout.event_date.desc())
    ))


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
    now_utc: datetime | None = None,
) -> tuple[int, int]:
    """Delete ungraded recommendations for (date, sport, model_version) and any
    ungraded parlays whose legs reference them. Graded rows are preserved.

    When ``now_utc`` is provided, games whose ``start_time_utc`` is already
    <= ``now_utc`` are excluded from deletion — a scheduled rerun (e.g. the
    evening/latenight recommend job) must not clear out picks for games that
    have already started or finished, only regenerate for games still ahead.

    Returns (parlays_deleted, recs_deleted).
    """
    start = datetime.combine(on_date, time.min, tzinfo=timezone.utc)
    end = start + timedelta(days=1)

    query = (
        session.query(Recommendation.id)
        .join(Game, Recommendation.game_id == Game.id)
        .filter(
            Recommendation.sport == sport,
            Recommendation.model_version == model_version,
            Recommendation.result.is_(None),
            Game.start_time_utc >= start,
            Game.start_time_utc < end,
        )
    )
    if now_utc is not None:
        query = query.filter(Game.start_time_utc > now_utc)

    rec_ids = [rid for (rid,) in query.all()]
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

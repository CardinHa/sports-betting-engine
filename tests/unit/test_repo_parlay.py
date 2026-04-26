from datetime import datetime, timezone, date
from sbx.data.db import reset_engine_for_tests, migrate, session_scope
from sbx.data.schema import Game, Recommendation
from sbx.data.repo import list_approved_recs_for_date, insert_parlay
from sbx.parlay.builder import LegCandidate, ParlayCandidate


def test_list_approved_recs_for_date(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'p.db'}")
    reset_engine_for_tests()
    migrate()
    with session_scope() as s:
        g = Game(sport="MLB", home_team="NYY", away_team="BOS",
                 start_time_utc=datetime(2026, 4, 17, 23, 0, tzinfo=timezone.utc),
                 status="scheduled", source="mock")
        s.add(g); s.flush()
        now = datetime.now(tz=timezone.utc)
        for status in ["proposed", "rejected", "proposed"]:
            s.add(Recommendation(
                game_id=g.id, sport="MLB", market="moneyline", side="home",
                price_american=-150, model_prob=0.6, market_prob=0.55,
                edge=0.05, ev=0.02, kelly_fraction=0.05,
                suggested_units=1.5, suggested_stake=15.0, confidence=72,
                tier="High", risk_score=0.3, status=status,
                model_version="test", created_at_utc=now,
            ))

    with session_scope() as s:
        recs = list_approved_recs_for_date(s, date(2026, 4, 17), sport="MLB")
    assert len(recs) == 2  # only the two "proposed"


def test_insert_parlay_persists_with_legs(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'q.db'}")
    reset_engine_for_tests()
    migrate()
    now = datetime.now(tz=timezone.utc)

    # Seed two approved recs on two games
    with session_scope() as s:
        rec_ids = []
        for i in range(2):
            g = Game(sport="MLB", home_team=f"A{i}", away_team=f"B{i}",
                     start_time_utc=datetime(2026, 4, 17, 23, 0, tzinfo=timezone.utc),
                     status="scheduled", source="mock")
            s.add(g); s.flush()
            r = Recommendation(
                game_id=g.id, sport="MLB", market="moneyline", side="home",
                price_american=-150, model_prob=0.6, market_prob=0.55,
                edge=0.05, ev=0.02, kelly_fraction=0.05,
                suggested_units=1.5, suggested_stake=15.0, confidence=72,
                tier="High", risk_score=0.3, status="proposed",
                model_version="test", created_at_utc=now,
            )
            s.add(r); s.flush()
            rec_ids.append((r.id, g.id))

    legs = [
        LegCandidate(recommendation_id=rec_ids[0][0], game_id=rec_ids[0][1],
                     market="moneyline", side="home", line=None, model_prob=0.6,
                     price_american=-150, tier="High", confidence=72),
        LegCandidate(recommendation_id=rec_ids[1][0], game_id=rec_ids[1][1],
                     market="moneyline", side="home", line=None, model_prob=0.62,
                     price_american=-140, tier="High", confidence=70),
    ]
    cand = ParlayCandidate(
        template="conservative", num_legs=2, joint_prob=0.37, market_joint_prob=0.35,
        corr_adjustment=0.0, payout_decimal=3.9, ev=0.44, confidence=71.0, legs=legs,
    )

    with session_scope() as s:
        pid = insert_parlay(s, candidate=cand, suggested_units=0.75,
                            suggested_stake=7.5, tier="High",
                            model_version="test", created_at_utc=now)

    assert pid is not None
    with session_scope() as s:
        from sbx.data.schema import Parlay, ParlayLeg
        p = s.query(Parlay).filter_by(id=pid).one()
        assert p.num_legs == 2
        assert p.template == "conservative"
        assert s.query(ParlayLeg).filter_by(parlay_id=pid).count() == 2

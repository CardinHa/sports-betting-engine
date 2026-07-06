from datetime import date

from freezegun import freeze_time

from sbx.data.db import migrate, reset_engine_for_tests, session_scope
from sbx.data.schema import Parlay, ParlayLeg, Recommendation
from sbx.pipelines.ingest_mlb import ingest_mlb_day
from sbx.pipelines.parlay_mlb import build_parlays_for_date
from sbx.pipelines.recommend_mlb import recommend_mlb_day
from sbx.providers.base import register_default_providers


@freeze_time("2026-04-17 12:00:00")
def test_end_to_end_ingest_recommend_parlay(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'e2e.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    reset_engine_for_tests()
    migrate()
    register_default_providers()

    d = date(2026, 4, 17)
    ingest_mlb_day(d)
    rr = recommend_mlb_day(d)
    assert rr.approved > 0

    pr = build_parlays_for_date(d)
    assert pr.candidates_considered > 0

    with session_scope() as s:
        parlays = s.query(Parlay).all()
        legs = s.query(ParlayLeg).all()
        # every leg references a valid rec
        rec_ids = {r.id for r in s.query(Recommendation).all()}
        for leg in legs:
            assert leg.recommendation_id in rec_ids
        for p in parlays:
            assert p.num_legs == sum(1 for leg in legs if leg.parlay_id == p.id)
            assert 0.0 <= p.joint_prob <= 1.0
            assert p.payout_decimal > 1.0
            assert p.suggested_units > 0

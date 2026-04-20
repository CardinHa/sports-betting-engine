from datetime import date
from sbx.data.db import reset_engine_for_tests, migrate, session_scope
from sbx.data.schema import Recommendation
from sbx.pipelines.ingest_mlb import ingest_mlb_day
from sbx.pipelines.recommend_mlb import recommend_mlb_day
from sbx.providers.base import register_default_providers


def test_recommend_emits_ml_both_sides_and_totals(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'t.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    reset_engine_for_tests()
    migrate()
    register_default_providers()

    d = date(2026, 4, 17)
    ingest_mlb_day(d)
    recommend_mlb_day(d)

    with session_scope() as s:
        recs = s.query(Recommendation).all()
        markets = {(r.market, r.side) for r in recs}
        assert ("moneyline", "home") in markets
        assert ("moneyline", "away") in markets
        assert ("total", "over") in markets
        assert ("total", "under") in markets

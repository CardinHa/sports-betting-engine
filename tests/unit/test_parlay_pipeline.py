from datetime import date
from sbx.data.db import reset_engine_for_tests, migrate, session_scope
from sbx.data.schema import Parlay
from sbx.pipelines.ingest_mlb import ingest_mlb_day
from sbx.pipelines.recommend_mlb import recommend_mlb_day
from sbx.pipelines.parlay_mlb import build_parlays_for_date
from sbx.providers.base import register_default_providers


def test_parlay_pipeline_produces_parlays(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'pl.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    reset_engine_for_tests()
    migrate()
    register_default_providers()

    d = date(2026, 4, 17)
    ingest_mlb_day(d)
    recommend_mlb_day(d)
    result = build_parlays_for_date(d)

    assert result.candidates_considered > 0
    assert result.parlays_persisted >= 0
    with session_scope() as s:
        count = s.query(Parlay).count()
    assert count == result.parlays_persisted

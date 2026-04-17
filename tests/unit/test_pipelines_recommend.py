from datetime import date

from sbx.data.db import migrate, session_scope
from sbx.data.schema import Recommendation
from sbx.pipelines.ingest_mlb import ingest_mlb_day
from sbx.pipelines.recommend_mlb import recommend_mlb_day
from sbx.providers.base import register_default_providers


def test_recommend_mlb_day_produces_recs():
    migrate()
    register_default_providers()
    ingest_mlb_day(date(2026, 4, 17))
    result = recommend_mlb_day(date(2026, 4, 17))
    assert result.total_evaluated >= 1
    with session_scope() as s:
        recs = s.query(Recommendation).all()
        for r in recs:
            assert r.tier in ("Very High", "High", "Moderate", "Low", "Pass")
            assert r.suggested_units >= 0
            assert 0 < r.model_prob < 1
            assert r.status in ("proposed", "rejected")

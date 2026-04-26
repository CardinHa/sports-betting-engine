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


def test_recommend_mlb_day_is_idempotent():
    migrate()
    register_default_providers()
    d = date(2026, 4, 17)
    ingest_mlb_day(d)
    recommend_mlb_day(d)
    with session_scope() as s:
        first = s.query(Recommendation).count()
    assert first > 0
    recommend_mlb_day(d)
    with session_scope() as s:
        second = s.query(Recommendation).count()
    assert second == first, f"recommend should be idempotent: {first} -> {second}"


def test_recommend_mlb_day_preserves_graded_recs():
    from datetime import datetime, timezone

    migrate()
    register_default_providers()
    d = date(2026, 4, 17)
    ingest_mlb_day(d)
    recommend_mlb_day(d)

    with session_scope() as s:
        first = s.query(Recommendation).all()
        first_id = first[0].id
        first[0].result = "hit"
        first[0].realized_units = 1.0
        first[0].graded_at_utc = datetime.now(tz=timezone.utc)
        first_count = len(first)

    recommend_mlb_day(d)

    with session_scope() as s:
        graded = s.get(Recommendation, first_id)
        assert graded is not None, "graded rec was deleted on rerun"
        assert graded.result == "hit"
        total = s.query(Recommendation).count()
    assert total >= first_count, "rerun should not lose graded data"

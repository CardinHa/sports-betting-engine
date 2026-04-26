from datetime import date

from sbx.data.db import migrate, session_scope
from sbx.data.schema import ActualResult
from sbx.pipelines.ingest_mlb import ingest_mlb_day
from sbx.pipelines.results_mlb import ingest_results_mlb
from sbx.providers.base import register_default_providers


def test_ingest_results_stores_actual_results():
    migrate()
    register_default_providers()
    ingest_mlb_day(date(2026, 4, 17))
    result = ingest_results_mlb(date(2026, 4, 17))
    assert result.results_stored >= 3
    with session_scope() as s:
        assert s.query(ActualResult).count() == result.results_stored


def test_ingest_results_idempotent():
    migrate()
    register_default_providers()
    ingest_mlb_day(date(2026, 4, 17))
    r1 = ingest_results_mlb(date(2026, 4, 17))
    r2 = ingest_results_mlb(date(2026, 4, 17))
    assert r2.results_stored == r1.results_stored
    with session_scope() as s:
        assert s.query(ActualResult).count() == r1.results_stored

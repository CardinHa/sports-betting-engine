# tests/unit/test_qa_retriever.py
from datetime import UTC, date, datetime

import pytest

from sbx.data.db import migrate, reset_engine_for_tests, session_scope
from sbx.data.schema import Game, Recommendation
from sbx.qa.retriever import PickContext, load_pick_context, load_picks_for_question


def _seed_game_and_rec(rec_kwargs: dict | None = None):
    with session_scope() as s:
        g = Game(
            sport="MLB", ext_id="g1", home_team="BOS", away_team="NYY",
            start_time_utc=datetime(2026, 4, 17, 23, 0, tzinfo=UTC),
            status="scheduled", source="mock",
        )
        s.add(g)
        s.flush()
        kwargs = {
            "game_id": g.id, "sport": "MLB", "market": "moneyline", "side": "away",
            "price_american": -150, "model_prob": 0.523, "market_prob": 0.446,
            "edge": 0.077, "ev": 0.154, "kelly_fraction": 0.10, "suggested_units": 2.0,
            "suggested_stake": 20.0, "confidence": 70.0, "tier": "High", "risk_score": 0.5,
            "status": "proposed", "model_version": "v1",
            "rationale_json": {"gate_reason": "approved", "feature_top": "era_diff"},
            "created_at_utc": datetime(2026, 4, 17, 12, 0, tzinfo=UTC),
        }
        kwargs.update(rec_kwargs or {})
        r = Recommendation(**kwargs)
        s.add(r)
        s.flush()
        return g.id, r.id


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'qa.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    reset_engine_for_tests()
    migrate()
    yield


def test_load_pick_context_ungraded(db):
    _, rec_id = _seed_game_and_rec()
    ctx = load_pick_context(rec_id)
    assert isinstance(ctx, PickContext)
    assert ctx.rec["market"] == "moneyline"
    assert ctx.rationale["feature_top"] == "era_diff"
    assert ctx.graded_outcome is None


def test_load_pick_context_graded(db):
    _, rec_id = _seed_game_and_rec({"status": "settled", "result": "hit"})
    ctx = load_pick_context(rec_id)
    assert ctx.graded_outcome == "hit"


def test_load_pick_context_missing(db):
    with pytest.raises(ValueError, match="not found"):
        load_pick_context(999999)


def test_load_picks_for_question_keyword_match(db):
    _seed_game_and_rec()
    results = load_picks_for_question("how's moneyline doing?", today=date(2026, 4, 17))
    assert len(results) >= 1
    assert results[0].rec["market"] == "moneyline"


def test_load_picks_for_question_fallback_to_today(db):
    _seed_game_and_rec()
    results = load_picks_for_question("what's up", today=date(2026, 4, 17))
    assert len(results) == 1

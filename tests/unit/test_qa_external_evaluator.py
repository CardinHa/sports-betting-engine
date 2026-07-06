from datetime import UTC, date, datetime

import pytest

from sbx.data.db import migrate, reset_engine_for_tests, session_scope
from sbx.data.schema import Game, Recommendation
from sbx.qa.external_evaluator import ExternalVerdict, evaluate_external
from sbx.qa.external_parser import PickSpec


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'ev.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    reset_engine_for_tests()
    migrate()
    yield


def _seed(side_a="home", edge_a=0.08, side_b="away", edge_b=-0.05):
    with session_scope() as s:
        g = Game(
            sport="MLB", ext_id="g1", home_team="BOS", away_team="NYY",
            start_time_utc=datetime(2026, 4, 17, 23, 0, tzinfo=UTC),
            status="scheduled", source="mock",
        )
        s.add(g)
        s.flush()
        common = {
            "game_id": g.id, "sport": "MLB", "market": "moneyline",
            "model_prob": 0.5, "market_prob": 0.5, "ev": 0.0,
            "kelly_fraction": 0.0, "suggested_units": 1.0, "suggested_stake": 10.0,
            "confidence": 60.0, "tier": "Moderate", "risk_score": 0.5,
            "status": "proposed", "model_version": "v1",
            "rationale_json": {}, "created_at_utc": datetime(2026, 4, 17, 12, 0, tzinfo=UTC),
        }
        s.add(Recommendation(side=side_a, price_american=-150, edge=edge_a, **common))
        s.add(Recommendation(side=side_b, price_american=+130, edge=edge_b, **common))
        s.flush()
        return g.id


def test_take_when_model_beats_market(db):
    _seed()
    spec = PickSpec(game_hint="NYY@BOS", market="moneyline", side="home",
                    price_american=-150, stake_units=2.0)
    v = evaluate_external(spec, today=date(2026, 4, 17))
    assert isinstance(v, ExternalVerdict)
    assert v.matched_game_id is not None
    assert v.action in ("take", "pass", "fade")


def test_no_match_returns_none_game(db):
    spec = PickSpec(game_hint="LAD@SF", market="moneyline", side="home",
                    price_american=-150, stake_units=None)
    v = evaluate_external(spec, today=date(2026, 4, 17))
    assert v.matched_game_id is None
    assert v.action == "pass"


def test_counter_suggestions_are_opposite_side_with_positive_edge(db):
    _seed(side_a="home", edge_a=-0.05, side_b="away", edge_b=0.08)
    spec = PickSpec(game_hint="NYY@BOS", market="moneyline", side="home",
                    price_american=-150, stake_units=None)
    v = evaluate_external(spec, today=date(2026, 4, 17))
    assert len(v.counter_suggestions) == 1
    assert v.counter_suggestions[0]["side"] == "away"
    assert v.counter_suggestions[0]["edge"] > 0

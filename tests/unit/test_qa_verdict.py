from sbx.qa.external_evaluator import ExternalVerdict
from sbx.qa.external_parser import PickSpec
from sbx.qa.retriever import PickContext
from sbx.qa.verdict import build_answer_from_external, build_answer_from_pick


def _pick_ctx(**overrides):
    base = {
        "id": 42, "game_id": 1, "market": "moneyline", "side": "away",
        "price_american": -150, "model_prob": 0.523, "market_prob": 0.446,
        "edge": 0.077, "ev": 0.154, "suggested_units": 2.0,
        "confidence": 70.0, "tier": "High", "status": "proposed",
        "result": None, "realized_units": None, "line": None, "model_version": "v1",
    }
    base.update(overrides)
    return PickContext(rec=base, rationale={"gate_reason": "approved"})


def test_pick_answer_has_numeric_facts():
    ctx = _pick_ctx()
    a = build_answer_from_pick(ctx, question=None)
    assert a.kind == "internal"
    assert "+7.7%" in a.numeric_facts["edge"]
    assert "+15.4%" in a.numeric_facts["ev"]
    assert a.numeric_facts["price"] == "-150"


def test_pick_answer_includes_graded_outcome_when_settled():
    ctx = _pick_ctx(status="settled", result="hit")
    ctx.graded_outcome = "hit"
    a = build_answer_from_pick(ctx, question=None)
    assert "hit" in " ".join(a.talking_points).lower()


def test_external_answer_shape():
    spec = PickSpec(game_hint="NYY@BOS", market="moneyline", side="home",
                    price_american=-150, stake_units=2.0)
    v = ExternalVerdict(
        spec=spec, matched_game_id=1,
        model_prob=0.60, market_prob=0.60,
        edge=0.0, ev=0.0, action="pass",
        reasons=["flat edge"], counter_suggestions=[],
    )
    a = build_answer_from_external(v)
    assert a.kind == "external"
    assert a.external is v
    assert a.numeric_facts["price"] == "-150"
    assert a.numeric_facts["action"] == "pass"


def test_question_becomes_talking_point():
    ctx = _pick_ctx()
    a = build_answer_from_pick(ctx, question="why is this High tier?")
    assert any("High tier" in tp for tp in a.talking_points)

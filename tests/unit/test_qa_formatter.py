import json

from sbx.qa.retriever import PickContext
from sbx.qa.sanitizer import SanitizeResult
from sbx.qa.verdict import QAAnswer, build_answer_from_pick
from sbx.reporting.qa_formatter import format_qa_json, format_qa_text


def _sample_answer() -> QAAnswer:
    ctx = PickContext(
        rec={
            "id": 42, "game_id": 1, "market": "moneyline", "side": "away",
            "price_american": -150, "model_prob": 0.523, "market_prob": 0.446,
            "edge": 0.077, "ev": 0.154, "suggested_units": 2.0,
            "confidence": 70.0, "tier": "High", "status": "proposed",
            "result": None, "realized_units": None, "line": None,
            "model_version": "v1",
        },
        rationale={"gate_reason": "approved"},
    )
    return build_answer_from_pick(ctx, question=None)


def test_format_text_contains_core_numbers():
    answer = _sample_answer()
    prose = SanitizeResult(prose="Solid pick with good edge.", flagged=[])
    out = format_qa_text(answer, prose)
    assert "+7.7%" in out or "+7.7" in out
    assert "-150" in out
    assert "Solid pick" in out


def test_format_text_shows_banner_when_degraded():
    answer = _sample_answer()
    out = format_qa_text(answer, None)
    assert "LLM unavailable" in out
    assert "-150" in out


def test_format_text_shows_banner_when_discarded():
    answer = _sample_answer()
    prose = SanitizeResult(prose="⟨?⟩", flagged=["+9.9%"], discarded=True)
    out = format_qa_text(answer, prose)
    assert "discarded" in out.lower()
    assert "-150" in out


def test_format_json_structure():
    answer = _sample_answer()
    prose = SanitizeResult(prose="All good.", flagged=[])
    out = format_qa_json(answer, prose)
    data = json.loads(out)
    assert data["kind"] == "internal"
    assert data["numeric_facts"]["price"] == "-150"
    assert data["prose"] == "All good."
    assert data["degraded"] is False


def test_format_json_degraded_null_prose():
    answer = _sample_answer()
    out = format_qa_json(answer, None)
    data = json.loads(out)
    assert data["prose"] is None
    assert data["degraded"] is True

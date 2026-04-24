# src/sbx/qa/verdict.py
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from sbx.qa.external_evaluator import ExternalVerdict
from sbx.qa.retriever import PickContext


Kind = Literal["internal", "external"]


@dataclass
class QAAnswer:
    kind: Kind
    context: PickContext | None = None
    external: ExternalVerdict | None = None
    numeric_facts: dict = field(default_factory=dict)
    talking_points: list[str] = field(default_factory=list)


def _pct(x: float) -> str:
    return f"{x:+.1%}" if x != 0 else "0.0%"


def _signed_int(x: int) -> str:
    return f"{x:+d}" if x > 0 else f"{x}"


def build_answer_from_pick(ctx: PickContext, question: str | None) -> QAAnswer:
    rec = ctx.rec
    facts = {
        "edge": _pct(rec["edge"]),
        "ev": _pct(rec["ev"]),
        "model_prob": f"{rec['model_prob']:.1%}",
        "market_prob": f"{rec['market_prob']:.1%}",
        "price": _signed_int(rec["price_american"]),
        "suggested_units": f"{rec['suggested_units']:.1f}u",
        "tier": rec["tier"],
    }
    hr = ctx.hit_rate
    if hr is not None and hr.total > 0:
        facts["hit_rate"] = f"{hr.hits}/{hr.total}"

    talking = [
        f"{rec['tier']} tier pick on {rec['market']} ({rec['side']}).",
        f"Edge {facts['edge']}, EV {facts['ev']}.",
    ]
    if ctx.graded_outcome is not None:
        talking.append(f"Graded outcome: {ctx.graded_outcome}.")
    reason = ctx.rationale.get("gate_reason")
    if reason:
        talking.append(f"Gate reason: {reason}.")
    if question:
        talking.append(f"User question: {question}")

    return QAAnswer(
        kind="internal", context=ctx,
        numeric_facts=facts, talking_points=talking,
    )


def build_answer_from_external(v: ExternalVerdict) -> QAAnswer:
    facts = {
        "edge": _pct(v.edge),
        "ev": _pct(v.ev),
        "model_prob": f"{v.model_prob:.1%}",
        "market_prob": f"{v.market_prob:.1%}",
        "price": _signed_int(v.spec.price_american),
        "action": v.action,
    }
    if v.spec.stake_units is not None:
        facts["stake"] = f"{v.spec.stake_units:.1f}u"
    talking = [
        f"Action: {v.action.upper()}.",
        f"Edge {facts['edge']} at price {facts['price']}.",
        *v.reasons,
    ]
    if v.counter_suggestions:
        top = v.counter_suggestions[0]
        talking.append(
            f"Counter-suggestion: {top['side']} {_signed_int(top['price_american'])} "
            f"(edge {_pct(top['edge'])})."
        )
        facts["counter_edge"] = _pct(top["edge"])
        facts["counter_price"] = _signed_int(top["price_american"])

    return QAAnswer(
        kind="external", external=v,
        numeric_facts=facts, talking_points=talking,
    )

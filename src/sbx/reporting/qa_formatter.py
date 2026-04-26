from __future__ import annotations

import json
from dataclasses import asdict

from sbx.qa.sanitizer import SanitizeResult
from sbx.qa.verdict import QAAnswer


_SEP = "=" * 70
_SUB = "-" * 70


def _rec_header(answer: QAAnswer) -> list[str]:
    lines = []
    if answer.kind == "internal" and answer.context is not None:
        r = answer.context.rec
        lines.append(f"  PICK #{r['id']}  game {r['game_id']} — {r['market']} ({r['side']})")
    elif answer.kind == "external" and answer.external is not None:
        v = answer.external
        lines.append(
            f"  EXTERNAL PICK — {v.spec.game_hint}  {v.spec.market} ({v.spec.side})"
        )
    return lines


def _facts_block(answer: QAAnswer) -> list[str]:
    f = answer.numeric_facts
    lines = []
    row1 = (
        f"  Price: {f.get('price','?'):>6}   "
        f"Model: {f.get('model_prob','?')}   Market: {f.get('market_prob','?')}"
    )
    row2 = f"  Edge:  {f.get('edge','?')}   EV: {f.get('ev','?')}"
    lines.append(row1)
    lines.append(row2)
    if "tier" in f:
        lines.append(f"  Tier:  {f['tier']}   Suggested: {f.get('suggested_units','?')}")
    if "action" in f:
        lines.append(f"  Action: {f['action'].upper()}")
    if "hit_rate" in f:
        lines.append(f"  Hit rate: {f['hit_rate']}")
    if answer.kind == "external" and answer.external is not None:
        for c in answer.external.counter_suggestions:
            lines.append(
                f"  Counter: {c['side']} ({c['price_american']:+d}) edge {c['edge']:+.2%}"
            )
    return lines


def format_qa_text(answer: QAAnswer, prose_result: SanitizeResult | None) -> str:
    lines = [_SEP]
    lines.extend(_rec_header(answer))
    lines.append(_SEP)
    lines.extend(_facts_block(answer))
    lines.append(_SUB)
    if prose_result is None:
        lines.append("  ⚠ LLM unavailable; showing raw context.")
    elif prose_result.discarded:
        lines.append("  ⚠ LLM response contained unverifiable numbers; discarded.")
    else:
        lines.append(f"  {prose_result.prose}")
        if prose_result.flagged:
            lines.append(f"  (sanitized: {len(prose_result.flagged)} token(s) flagged)")
    lines.append(_SEP)
    return "\n".join(lines)


def format_qa_json(answer: QAAnswer, prose_result: SanitizeResult | None) -> str:
    degraded = prose_result is None or prose_result.discarded
    ext = asdict(answer.external) if answer.external is not None else None
    ctx = asdict(answer.context) if answer.context is not None else None
    payload = {
        "kind": answer.kind,
        "numeric_facts": answer.numeric_facts,
        "talking_points": answer.talking_points,
        "context": ctx,
        "external": ext,
        "prose": prose_result.prose if (prose_result and not prose_result.discarded) else None,
        "flagged": prose_result.flagged if prose_result else [],
        "degraded": degraded,
    }
    return json.dumps(payload, indent=2, default=str)

from __future__ import annotations

import json


def format_recommendation_text(rec: dict) -> str:
    lines = []
    lines.append(f"{'='*60}")
    lines.append(f"  {rec['game']} — {rec['market'].title()} ({rec['side'].title()})")
    lines.append(f"{'='*60}")
    lines.append(f"  Price:          {rec['price_american']:+d}")
    lines.append(f"  Model Prob:     {rec['model_prob']:.1%}")
    lines.append(f"  Market Prob:    {rec['market_prob']:.1%}")
    lines.append(f"  Edge:           {rec['edge']:.2%}")
    lines.append(f"  EV:             {rec['ev']:.2%}")
    lines.append(f"  Confidence:     {rec['confidence']:.1f} ({rec['tier']})")
    lines.append(f"  Risk Score:     {rec['risk_score']:.2f}")
    lines.append(f"  Suggested:      {rec['suggested_units']}u (${rec['suggested_stake']:.2f})")
    lines.append(f"  Status:         {rec['status'].upper()}")
    hr = rec.get("hit_rate")
    if hr and hr.get("total", 0) > 0:
        lines.append(f"  Historical:     {hr['hits']}/{hr['total']} ({hr['rate']:.0%}) hit rate")
    rationale = rec.get("rationale")
    if rationale:
        lines.append(f"  Reasoning:")
        for k, v in rationale.items():
            lines.append(f"    {k}: {v}")
    lines.append(f"{'='*60}")
    return "\n".join(lines)


def format_recommendation_json(rec: dict) -> str:
    return json.dumps(rec, indent=2, default=str)


def format_day_summary(recs: list[dict]) -> str:
    if not recs:
        return "No recommendations for this date."
    lines = []
    proposed = [r for r in recs if r["status"] == "proposed"]
    rejected = [r for r in recs if r["status"] == "rejected"]
    lines.append(f"\n{'='*60}")
    lines.append(f"  DAILY SUMMARY — {len(proposed)} proposed, {len(rejected)} rejected")
    lines.append(f"{'='*60}")
    total_units = sum(r["suggested_units"] for r in proposed)
    total_stake = sum(r["suggested_stake"] for r in proposed)
    lines.append(f"  Total Units: {total_units:.1f}u  |  Total Stake: ${total_stake:.2f}")
    lines.append("")
    for r in proposed:
        lines.append(format_recommendation_text(r))
        lines.append("")
    if rejected:
        lines.append(f"  --- Rejected ({len(rejected)}) ---")
        for r in rejected:
            lines.append(f"  {r['game']} ({r['market']}/{r['side']}): {r.get('rationale', {}).get('gate_reason', 'n/a')}")
    return "\n".join(lines)

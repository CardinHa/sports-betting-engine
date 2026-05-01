from __future__ import annotations

import json


def format_recommendation_text(rec: dict) -> str:
    lines = []
    line_val = rec.get("line")
    line_str = f" {line_val}" if line_val is not None else ""
    lines.append(f"{'='*60}")
    lines.append(f"  {rec['game']} — {rec['market'].title()}{line_str} ({rec['side'].title()})")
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


def format_day_summary(recs: list[dict], parlays: list[dict] | None = None) -> str:
    parlays = parlays or []
    if not recs and not parlays:
        return "No recommendations for this date."
    lines = []
    proposed = [r for r in recs if r["status"] == "proposed"]
    rejected = [r for r in recs if r["status"] == "rejected"]
    lines.append(f"\n{'='*60}")
    parlay_count = len(parlays)
    lines.append(
        f"  DAILY SUMMARY — {len(proposed)} straight proposed, "
        f"{len(rejected)} rejected, {parlay_count} parlays proposed"
    )
    lines.append(f"{'='*60}")
    total_units = sum(r["suggested_units"] for r in proposed)
    total_stake = sum(r["suggested_stake"] for r in proposed)
    parlay_units = sum(p["suggested_units"] for p in parlays)
    parlay_stake = sum(p["suggested_stake"] for p in parlays)
    lines.append(
        f"  Straight: {total_units:.1f}u  (${total_stake:.2f})  |  "
        f"Parlay: {parlay_units:.1f}u  (${parlay_stake:.2f})"
    )
    lines.append("")
    for r in proposed:
        lines.append(format_recommendation_text(r))
        lines.append("")
    if rejected:
        lines.append(f"  --- Rejected ({len(rejected)}) ---")
        for r in rejected:
            line_val = r.get("line")
            line_str = f" {line_val}" if line_val is not None else ""
            lines.append(f"  {r['game']} ({r['market']}{line_str}/{r['side']}): {r.get('rationale', {}).get('gate_reason', 'n/a')}")
        lines.append("")
    if parlays:
        lines.append(f"{'='*60}")
        lines.append(f"  PARLAYS — {parlay_count} proposed")
        lines.append(f"{'='*60}")
        for p in parlays:
            lines.append(
                f"  #{p['id']}  template={p['template']}  {p['num_legs']} legs  "
                f"{p['suggested_units']:.2f}u (${p['suggested_stake']:.2f})  "
                f"tier={p['tier']}  joint={p['joint_prob']:.3f}  payout={p['payout_decimal']:.2f}x"
            )
            for leg in p.get("legs", []):
                lines.append(f"      • {leg['label']}")
            lines.append("")
    return "\n".join(lines)


def format_evaluation_text(report) -> str:
    lines = []
    lines.append(f"\n{'='*60}")
    lines.append(f"  EVALUATION REPORT — {report.date_from} to {report.date_to}")
    lines.append(f"{'='*60}")
    gr = report.grade_result
    lines.append(f"  Graded: {gr.total} recs ({gr.hits} hits, {gr.misses} misses, {gr.pushes} pushes, {gr.voids} voids)")
    lines.append(f"  Brier Score: {report.brier:.3f}")
    lines.append("")

    market_rows = [r for r in report.hit_rates if "/" not in r.group and r.group[0].islower()]
    tier_rows = [r for r in report.hit_rates if "/" not in r.group and r.group[0].isupper()]

    if market_rows:
        lines.append("  HIT RATE BY MARKET")
        lines.append(f"  {'─'*40}")
        for r in market_rows:
            lines.append(f"  {r.group:<14} {r.hits}/{r.total}  {r.rate:.1%}")
        lines.append("")

    if tier_rows:
        lines.append("  HIT RATE BY TIER")
        lines.append(f"  {'─'*40}")
        for r in tier_rows:
            lines.append(f"  {r.group:<14} {r.hits}/{r.total}  {r.rate:.1%}")
        lines.append("")

    lines.append("  ROI")
    lines.append(f"  {'─'*40}")
    rf = report.roi_flat
    rt = report.roi_tiered
    lines.append(f"  Flat (1u):   {rf.roi_pct:+.1f}%  ({rf.total_staked:.1f}u staked → {rf.total_returned:.1f}u returned)")
    lines.append(f"  Tiered:      {rt.roi_pct:+.1f}%  ({rt.total_staked:.1f}u staked → {rt.total_returned:.1f}u returned)")
    lines.append("")

    if report.calibration:
        lines.append("  RELIABILITY CURVE")
        lines.append(f"  {'─'*40}")
        for b in report.calibration:
            if b.count == 0:
                continue
            bar_len = int(b.mean_observed * 20)
            bar = "█" * bar_len + "░" * (20 - bar_len)
            lines.append(f"  {b.bin_lower:.2f}-{b.bin_upper:.2f}  {bar}  {b.mean_predicted:.0%} pred / {b.mean_observed:.0%} obs (n={b.count})")
        lines.append("")

    if report.parlay_hit_rates:
        lines.append("  PARLAY HIT RATE BY LEGS")
        lines.append(f"  {'─'*40}")
        for r in report.parlay_hit_rates:
            lines.append(f"  {r.num_legs} legs: {r.hits}/{r.total}  {r.rate:.1%}")
        lines.append("")

    if report.parlay_payouts:
        lines.append("  PARLAY PAYOUT BY TEMPLATE")
        lines.append(f"  {'─'*40}")
        for r in report.parlay_payouts:
            lines.append(
                f"  {r.template:<14} n={r.total:<3}  "
                f"expected={r.expected_payout_avg:>8.2f}  "
                f"realized={r.realized_payout_avg:>8.2f}  "
                f"edge={r.edge_realized:+.2f}%"
            )
        lines.append("")

    if report.parlay_probs:
        lines.append("  PARLAY PROB GAP BY TEMPLATE × LEGS")
        lines.append(f"  {'─'*40}")
        for r in report.parlay_probs:
            lines.append(
                f"  {r.template:<14} {r.num_legs} legs  "
                f"model={r.avg_model_prob:.4f}  market={r.avg_market_prob:.4f}  "
                f"gap={r.prob_gap:+.4f}"
            )
        lines.append("")

    if report.parlay_corr_flags:
        lines.append("  CORRELATION FLAGS")
        lines.append(f"  {'─'*40}")
        for f in report.parlay_corr_flags:
            lines.append(f"  parlay #{f.parlay_id}  rho_adj={f.corr_adjustment:+.2f}  "
                         f"{f.result}  — {f.note}")
        lines.append("")

    if report.parlay_roi_flat.total_staked > 0 or report.parlay_roi_tiered.total_staked > 0:
        lines.append("  PARLAY ROI")
        lines.append(f"  {'─'*40}")
        prf = report.parlay_roi_flat
        prt = report.parlay_roi_tiered
        lines.append(
            f"  Flat (1u):   {prf.roi_pct:+.2f}%  "
            f"({prf.total_staked:.1f}u staked → {prf.total_returned:.1f}u returned)"
        )
        lines.append(
            f"  Tiered:      {prt.roi_pct:+.2f}%  "
            f"({prt.total_staked:.1f}u staked → {prt.total_returned:.1f}u returned)"
        )
        lines.append("")

    if any(b.count > 0 for b in report.parlay_calibration):
        lines.append("  PARLAY RELIABILITY CURVE")
        lines.append(f"  {'─'*40}")
        for b in report.parlay_calibration:
            if b.count == 0:
                continue
            bar_len = int(b.mean_observed * 20)
            bar = "█" * bar_len + "░" * (20 - bar_len)
            lines.append(
                f"  {b.bin_lower:.2f}-{b.bin_upper:.2f}  {bar}  "
                f"{b.mean_predicted:.0%} pred / {b.mean_observed:.0%} obs (n={b.count})"
            )
        lines.append("")

    if not (report.parlay_hit_rates or report.parlay_payouts or
            report.parlay_probs or report.parlay_corr_flags or
            report.parlay_roi_flat.total_staked > 0 or
            any(b.count > 0 for b in report.parlay_calibration)):
        lines.append("  PARLAYS: no graded parlays in range")
        lines.append("")

    lines.append(f"{'='*60}")
    return "\n".join(lines)


def format_parlay_board(parlays: list, *, rec_lookup: dict[int, object]) -> str:
    """Render a plain-text parlay board. One group per template."""
    if not parlays:
        return "PARLAY BOARD\n────────────────────────────────────────\n  (no parlays)\n"
    lines = ["PARLAY BOARD", "─" * 40]
    by_template: dict[str, list] = {}
    for p in parlays:
        by_template.setdefault(p.template, []).append(p)
    for tpl, group in by_template.items():
        lines.append(f"[{tpl}]")
        for p in sorted(group, key=lambda x: -x.confidence):
            legs_desc = []
            for leg in sorted(p.legs, key=lambda l: l.leg_order):
                rec = rec_lookup.get(leg.recommendation_id)
                if rec is None:
                    legs_desc.append(f"rec#{leg.recommendation_id}")
                else:
                    legs_desc.append(f"{rec.market} {rec.side}")
            lines.append(
                f"  #{p.id}  {p.suggested_units:.2f} u   "
                f"joint={p.joint_prob:.3f}  payout={p.payout_decimal:.2f}  "
                f"tier={p.tier}  {' + '.join(legs_desc)}"
            )
    return "\n".join(lines) + "\n"

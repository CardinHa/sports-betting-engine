from __future__ import annotations

import sys
from datetime import date, datetime, timezone
from typing import Optional

import typer
from rich.console import Console


def _ensure_utf8_streams() -> None:
    """Reconfigure stdout/stderr to UTF-8 with replacement on Windows non-TTY.

    Without this, redirecting `sbx evaluate > out.txt` on Windows crashes when
    Rich emits box-drawing or em-dash glyphs (cp1252 can't encode them).
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            pass


_ensure_utf8_streams()

from sbx.core.config import get_settings
from sbx.core.logging import configure_logging
from sbx.data.db import migrate, session_scope
from sbx.data.schema import Recommendation, Game
from sbx.pipelines.ingest_mlb import ingest_mlb_day, ingest_sport_day
from sbx.pipelines.recommend_mlb import recommend_mlb_day
from sbx.providers.base import register_default_providers
from sbx.evaluation.grader import grade_recommendations
from sbx.evaluation.report import build_evaluation_report
from sbx.pipelines.results_mlb import ingest_results_for_sport, ingest_results_mlb
from sbx.pipelines.backfill_mlb import backfill_mlb_range
from sbx.train.walk_forward import load_training_data, walk_forward_split, train_lgbm
from sbx.reporting.formatter import format_day_summary, format_evaluation_text, format_recommendation_json

app = typer.Typer(name="sbx", help="Sports Betting Engine — MLB research & recommendations")
console = Console()


def _setup() -> None:
    configure_logging()
    register_default_providers()
    migrate()


def _parse_date(d: str | None) -> date:
    if d is None:
        return datetime.now(tz=timezone.utc).date()
    return date.fromisoformat(d)


@app.command()
def doctor() -> None:
    """Check system health."""
    s = get_settings()
    console.print("[bold green]sbx doctor[/]")
    console.print(f"  DB:      {s.db_url}")
    console.print(f"  Mocks:   {s.use_mocks}")
    console.print(f"  Odds key: {'set' if s.odds_api_key else 'not set'}")
    _setup()
    console.print("[bold green]OK[/] — all systems operational")


@app.command()
def ingest(
    date_str: Optional[str] = typer.Option(None, "--date", "-d", help="YYYY-MM-DD (default: today UTC)"),
    sport: str = typer.Option(
        "MLB", "--sport", "-s",
        help="Sport to ingest: MLB, NBA, UFC, Tennis, or 'all' (in-season).",
    ),
) -> None:
    """Fetch schedule + odds for a sport and store to database."""
    _setup()
    d = _parse_date(date_str)
    sports = ["MLB", "NBA", "UFC", "Tennis"] if sport.lower() == "all" else [sport]
    total_games = 0
    total_odds = 0
    for sp in sports:
        console.print(f"Ingesting {sp} games for {d.isoformat()}...")
        try:
            result = ingest_sport_day(sp, d)
        except Exception as e:
            console.print(f"[yellow]{sp} ingest failed:[/] {e}")
            continue
        console.print(
            f"[green]{sp} done.[/] {result.games_stored} games, {result.odds_stored} odds stored."
        )
        total_games += result.games_stored
        total_odds += result.odds_stored
        if result.errors:
            for e in result.errors:
                console.print(f"[yellow]Warning:[/] {e}")
    if len(sports) > 1:
        console.print(f"[bold green]Total:[/] {total_games} games, {total_odds} odds across {len(sports)} sports.")


@app.command()
def recommend(
    date_str: Optional[str] = typer.Option(None, "--date", "-d", help="YYYY-MM-DD (default: today UTC)"),
) -> None:
    """Run models and produce recommendations for a date."""
    _setup()
    d = _parse_date(date_str)
    console.print(f"Running recommendations for {d.isoformat()}...")
    result = recommend_mlb_day(d)
    console.print(
        f"[green]Done.[/] {result.total_evaluated} evaluated, "
        f"{result.approved} proposed, {result.rejected} rejected."
    )
    if result.errors:
        for e in result.errors:
            console.print(f"[yellow]Warning:[/] {e}")

    from sbx.pipelines.parlay_mlb import build_parlays_for_date
    console.print(f"Building parlays for {d}...")
    pr = build_parlays_for_date(d)
    console.print(
        f"[green]Parlays:[/] {pr.parlays_persisted} persisted "
        f"({pr.candidates_considered} considered, {pr.filtered_out} filtered)."
    )


@app.command()
def show(
    date_str: Optional[str] = typer.Option(None, "--date", "-d", help="YYYY-MM-DD (default: today UTC)"),
    format_type: str = typer.Option("text", "--format", "-f", help="text|json"),
) -> None:
    """Display recommendations for a date."""
    _setup()
    d = _parse_date(date_str)
    with session_scope() as s:
        from sbx.data.repo import list_games_for_date
        games = list_games_for_date(s, d)
        game_ids = [g.id for g in games]
        if not game_ids:
            console.print("No games found for this date.")
            return
        recs = s.query(Recommendation).filter(Recommendation.game_id.in_(game_ids)).all()
        if not recs:
            console.print("No recommendations found for this date.")
            return
        game_map = {g.id: g for g in games}
        rec_dicts = []
        for r in recs:
            g = game_map.get(r.game_id)
            game_label = f"{g.home_team} vs {g.away_team}" if g else f"game#{r.game_id}"
            rec_dicts.append({
                "game": game_label,
                "market": r.market,
                "side": r.side,
                "line": r.line,
                "price_american": r.price_american,
                "model_prob": r.model_prob,
                "market_prob": r.market_prob,
                "edge": r.edge,
                "ev": r.ev,
                "confidence": r.confidence,
                "tier": r.tier,
                "suggested_units": r.suggested_units,
                "suggested_stake": r.suggested_stake,
                "risk_score": r.risk_score,
                "status": r.status,
                "rationale": r.rationale_json or {},
                "hit_rate": (r.rationale_json or {}).get("hit_rate"),
            })
    # Also pull proposed parlays for the date so they show up alongside straights.
    parlay_dicts: list[dict] = []
    with session_scope() as s:
        from sqlalchemy import select

        from sbx.data.schema import Parlay, ParlayLeg
        parlays = s.execute(
            select(Parlay).distinct()
            .join(ParlayLeg, ParlayLeg.parlay_id == Parlay.id)
            .join(Recommendation, Recommendation.id == ParlayLeg.recommendation_id)
            .where(Recommendation.game_id.in_(game_ids))
            .where(Parlay.status == "proposed")
            .order_by(Parlay.tier, Parlay.joint_prob.desc())
        ).scalars().all()
        for p in parlays:
            legs = list(s.scalars(
                select(ParlayLeg).where(ParlayLeg.parlay_id == p.id).order_by(ParlayLeg.leg_order)
            ))
            leg_summaries = []
            for leg in legs:
                r = s.get(Recommendation, leg.recommendation_id)
                if r is None:
                    continue
                g = game_map.get(r.game_id)
                game_label = f"{g.home_team} vs {g.away_team}" if g else f"game#{r.game_id}"
                line_str = f" {r.line}" if r.line is not None else ""
                leg_summaries.append({
                    "game": game_label,
                    "market": r.market,
                    "line": r.line,
                    "side": r.side,
                    "price_american": r.price_american,
                    "label": f"{game_label} {r.market}{line_str} {r.side} ({r.price_american:+d})",
                })
            parlay_dicts.append({
                "id": p.id,
                "template": p.template,
                "num_legs": p.num_legs,
                "joint_prob": p.joint_prob,
                "payout_decimal": p.payout_decimal,
                "tier": p.tier,
                "suggested_units": p.suggested_units,
                "suggested_stake": p.suggested_stake,
                "legs": leg_summaries,
            })

    if format_type == "json":
        for rd in rec_dicts:
            console.print(format_recommendation_json(rd))
        for pd in parlay_dicts:
            console.print(format_recommendation_json(pd))
    else:
        console.print(format_day_summary(rec_dicts, parlays=parlay_dicts))


@app.command()
def results(
    date_str: Optional[str] = typer.Option(None, "--date", "-d", help="YYYY-MM-DD (default: yesterday UTC)"),
    sport: str = typer.Option("MLB", "--sport", "-s", help="MLB | NBA | UFC | Tennis"),
) -> None:
    """Ingest actual results for a date and sport."""
    _setup()
    d = _parse_date(date_str)
    console.print(f"Ingesting {sport} results for {d.isoformat()}...")
    result = ingest_results_for_sport(sport, d)
    console.print(
        f"[green]Done.[/] {result.results_stored} results stored, "
        f"{result.games_not_found} games not found."
    )
    if result.errors:
        for e in result.errors:
            console.print(f"[yellow]Warning:[/] {e}")


@app.command()
def backfill(
    date_from: str = typer.Option(..., "--from", help="Start date YYYY-MM-DD"),
    date_to: str = typer.Option(..., "--to", help="End date YYYY-MM-DD"),
) -> None:
    """Backfill historical MLB schedule, results, and features (no odds)."""
    _setup()
    df = date.fromisoformat(date_from)
    dt = date.fromisoformat(date_to)
    console.print(f"Backfilling MLB {df} → {dt}  (Ctrl-C to checkpoint and stop)...")
    result = backfill_mlb_range(df, dt)
    console.print(
        f"[green]Done.[/] {result.dates_processed} dates processed, "
        f"{result.dates_skipped} skipped, "
        f"{result.games_processed} games, "
        f"{result.features_stored} features stored."
    )
    if result.errors:
        console.print(f"[yellow]{len(result.errors)} error(s):[/]")
        for e in result.errors[:10]:
            console.print(f"  {e}")


@app.command()
def train(
    date_from: str = typer.Option(..., "--from", help="Training data start YYYY-MM-DD"),
    date_to: str = typer.Option(..., "--to", help="Training data end YYYY-MM-DD"),
    model_version: str = typer.Option("wave2-lgbm-v1", "--model-version", help="Artifact version tag"),
) -> None:
    """Train LightGBM moneyline + totals models on backfilled historical data."""
    _setup()
    df = date.fromisoformat(date_from)
    dt = date.fromisoformat(date_to)
    console.print(f"Loading training data {df} → {dt}...")
    rows = load_training_data(df, dt)
    if not rows:
        console.print("[red]No training data found. Run `sbx backfill` first.[/]")
        raise typer.Exit(code=1)
    console.print(f"  {len(rows)} games with features + results loaded.")

    try:
        ds = walk_forward_split(rows)
    except ValueError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(code=1)

    console.print(
        f"  Split: train={len(ds.train_rows)} ({ds.train_end_date}), "
        f"val={len(ds.val_rows)} ({ds.val_start_date}→{ds.val_end_date}), "
        f"test={len(ds.test_rows)} ({ds.test_start_date}→)"
    )
    console.print(f"Training LightGBM models (version={model_version})...")
    result = train_lgbm(ds, model_version)

    console.print(f"[green]Moneyline:[/] Brier={result.moneyline_metrics.get('brier_score', 0):.4f}  "
                  f"cal_brier={result.moneyline_metrics.get('calibrated_brier', 0):.4f}  "
                  f"prob_std={result.moneyline_metrics.get('calibrated_std', 0):.4f}")
    console.print(f"[green]Totals:[/]    RMSE={result.totals_metrics.get('rmse', 0):.4f}")
    if result.promoted and result.moneyline_artifact:
        console.print(f"[green]PROMOTED → {result.moneyline_artifact.parent}[/]")
    else:
        console.print("[red]PROMOTION FAILED — artifacts NOT saved.[/]")
        for f in result.promotion_failures:
            console.print(f"  [yellow]✗[/] {f}")
        raise typer.Exit(code=1)


@app.command()
def grade(
    date_from: str = typer.Option(..., "--from", help="Start date YYYY-MM-DD"),
    date_to: str = typer.Option(..., "--to", help="End date YYYY-MM-DD"),
) -> None:
    """Grade recommendations and parlays against actual results."""
    _setup()
    df = date.fromisoformat(date_from)
    dt = date.fromisoformat(date_to)
    console.print(f"Grading recommendations from {df} to {dt}...")
    result = grade_recommendations(df, dt)
    console.print(
        f"[green]Recs graded:[/] {result.total} "
        f"({result.hits} hits, {result.misses} misses, "
        f"{result.pushes} pushes, {result.voids} voids)."
    )

    from sbx.evaluation.parlay_grader import grade_parlays
    pr = grade_parlays(df, dt)
    console.print(
        f"[green]Parlays graded:[/] {pr.total} "
        f"({pr.hits} hits, {pr.misses} misses, "
        f"{pr.pushes} pushes, {pr.voids} voids; "
        f"{pr.skipped_unsettled} skipped — legs not yet graded)."
    )


@app.command()
def evaluate(
    date_from: str = typer.Option(..., "--from", help="Start date YYYY-MM-DD"),
    date_to: str = typer.Option(..., "--to", help="End date YYYY-MM-DD"),
    model_version: Optional[str] = typer.Option(None, "--model-version", "-m"),
) -> None:
    """Grade + evaluate recommendations and display metrics report."""
    _setup()
    df = date.fromisoformat(date_from)
    dt = date.fromisoformat(date_to)
    console.print(f"Evaluating recommendations from {df} to {dt}...")
    report = build_evaluation_report(df, dt, model_version=model_version)
    console.print(format_evaluation_text(report))


@app.command("pl")
def pl_cmd() -> None:
    """All-time net P/L summary in units and USD."""
    _setup()
    from sqlalchemy import func, select

    from sbx.core.config import get_settings
    from sbx.data.db import session_scope
    from sbx.data.schema import Parlay, Recommendation

    unit = get_settings().unit_size
    with session_scope() as s:
        rec = s.execute(
            select(
                func.count(Recommendation.id),
                func.sum(Recommendation.realized_units),
                func.sum(Recommendation.suggested_units),
            ).where(Recommendation.status == "settled")
        ).first()
        par = s.execute(
            select(
                func.count(Parlay.id),
                func.sum(Parlay.realized_units),
                func.sum(Parlay.suggested_units),
            ).where(Parlay.status == "settled")
        ).first()

    rec_n, rec_pl, rec_st = rec[0], (rec[1] or 0.0), (rec[2] or 0.0)
    par_n, par_pl, par_st = par[0], (par[1] or 0.0), (par[2] or 0.0)
    total_pl = rec_pl + par_pl
    total_st = rec_st + par_st
    sign = "POSITIVE" if total_pl > 0.001 else ("NEGATIVE" if total_pl < -0.001 else "EVEN")
    roi = (total_pl / total_st * 100) if total_st > 0 else 0.0

    console.print(f"\n[bold]ALL-TIME P/L[/bold]   (1u = ${unit:.2f})")
    console.print(f"  Straight: {rec_n:>5d} settled  {rec_pl:+.2f}u  (${rec_pl*unit:+,.2f})")
    console.print(f"  Parlays:  {par_n:>5d} settled  {par_pl:+.2f}u  (${par_pl*unit:+,.2f})")
    console.print(f"  {'-'*48}")
    color = "green" if total_pl > 0 else ("red" if total_pl < 0 else "yellow")
    console.print(
        f"  [bold {color}]NET: {sign} {total_pl:+.2f}u  (${total_pl*unit:+,.2f})[/bold {color}]"
    )
    console.print(f"  Total staked: {total_st:.1f}u (${total_st*unit:,.2f})")
    console.print(f"  ROI: {roi:+.2f}%\n")


history_app = typer.Typer(help="Browse historical data.")
app.add_typer(history_app, name="history")


@history_app.command("parlays")
def history_parlays(last: int = typer.Option(20, "--last", help="Show last N parlays")) -> None:
    """Show recent parlays (newest first)."""
    _setup()
    from sbx.data.db import session_scope
    from sbx.data.schema import Parlay
    with session_scope() as s:
        rows = (
            s.query(Parlay)
            .order_by(Parlay.created_at_utc.desc())
            .limit(last)
            .all()
        )
        if not rows:
            console.print("No parlays yet.")
            return
        for p in rows:
            console.print(
                f"#{p.id}  {p.template:<12} legs={p.num_legs}  "
                f"joint={p.joint_prob:.3f}  payout={p.payout_decimal:.2f}  "
                f"tier={p.tier}  units={p.suggested_units:.2f}  "
                f"status={p.status}  result={p.result or '—'}"
            )


@app.command("ask")
def ask_cmd(
    target: str = typer.Argument(..., help="Recommendation ID or a natural-language question"),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON instead of text"),
) -> None:
    """Interrogate picks — by rec ID or free-form question."""
    _setup()
    from sbx.qa.llm import LLMUnavailable, get_llm_client
    from sbx.qa.retriever import load_pick_context, load_picks_for_question
    from sbx.qa.sanitizer import sanitize
    from sbx.qa.verdict import build_answer_from_pick
    from sbx.reporting.qa_formatter import format_qa_json, format_qa_text

    llm = get_llm_client()
    today = datetime.now(tz=timezone.utc).date()

    contexts = []
    if target.isdigit():
        contexts = [load_pick_context(int(target))]
    else:
        contexts = load_picks_for_question(target, today=today)
        if not contexts:
            console.print(f"No picks matched '{target}'. Try a rec ID or open-pick keywords.")
            return

    for ctx in contexts:
        question = target if not target.isdigit() else None
        answer = build_answer_from_pick(ctx, question)
        try:
            prose = llm.phrase(answer)
            sanitized = sanitize(prose, answer.numeric_facts)
        except LLMUnavailable:
            sanitized = None
        if json_out:
            console.print(format_qa_json(answer, sanitized))
        else:
            console.print(format_qa_text(answer, sanitized))


@app.command("ask-external")
def ask_external_cmd(
    text: Optional[str] = typer.Argument(None, help="Free-form pick text"),
    game: Optional[str] = typer.Option(None, "--game"),
    market: Optional[str] = typer.Option(None, "--market"),
    side: Optional[str] = typer.Option(None, "--side"),
    price: Optional[int] = typer.Option(None, "--price"),
    stake: Optional[float] = typer.Option(None, "--stake"),
    line: Optional[float] = typer.Option(None, "--line"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Evaluate an external pick — by flags or free-form text."""
    _setup()
    from sbx.qa.external_evaluator import evaluate_external
    from sbx.qa.external_parser import ParseUnavailable, parse_freeform, parse_structured
    from sbx.qa.llm import LLMUnavailable, get_llm_client
    from sbx.qa.sanitizer import sanitize
    from sbx.qa.verdict import build_answer_from_external
    from sbx.reporting.qa_formatter import format_qa_json, format_qa_text

    if game and market and side:
        flags = {"game": game, "market": market, "side": side,
                 "price": price or -110, "stake": stake, "line": line}
        spec = parse_structured(flags)
    elif text:
        llm = get_llm_client()
        try:
            result = parse_freeform(text, llm)
        except ParseUnavailable as e:
            console.print(f"Cannot parse free-form pick: {e}")
            console.print("Pass --game --market --side --price explicitly.")
            return
        spec = result.spec
    else:
        console.print("Provide either a free-form text or --game/--market/--side/--price flags.")
        raise typer.Exit(code=1)

    today = datetime.now(tz=timezone.utc).date()
    verdict = evaluate_external(spec, today=today)
    answer = build_answer_from_external(verdict)

    llm = get_llm_client()
    try:
        prose = llm.phrase(answer)
        sanitized = sanitize(prose, answer.numeric_facts)
    except LLMUnavailable:
        sanitized = None
    if json_out:
        console.print(format_qa_json(answer, sanitized))
    else:
        console.print(format_qa_text(answer, sanitized))


@app.command("chat")
def chat_cmd(
    date_str: Optional[str] = typer.Option(None, "--date", help="Anchor date (default: today UTC)"),
) -> None:
    """Open a REPL for Q&A over picks. Slash commands: /pick <id>, /quit."""
    _setup()
    from sbx.qa.llm import LLMUnavailable, get_llm_client
    from sbx.qa.retriever import load_pick_context, load_picks_for_question
    from sbx.qa.sanitizer import sanitize
    from sbx.qa.verdict import build_answer_from_pick
    from sbx.reporting.qa_formatter import format_qa_text

    today = _parse_date(date_str)
    llm = get_llm_client()
    history: list[tuple[str, str]] = []
    open_ctx = None

    console.print("[bold]sbx chat[/] — type /quit to exit, /pick <id> to drill into a pick.")
    while True:
        try:
            user_input = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            break
        if not user_input:
            continue
        if user_input in ("/quit", "/exit"):
            break
        if user_input.startswith("/pick "):
            try:
                rec_id = int(user_input.split()[1])
                open_ctx = load_pick_context(rec_id)
                answer = build_answer_from_pick(open_ctx, question=None)
            except (ValueError, IndexError) as e:
                console.print(f"Bad /pick command: {e}")
                continue
        else:
            if open_ctx is not None and any(w in user_input.lower() for w in ("this", "it", "the pick")):
                answer = build_answer_from_pick(open_ctx, question=user_input)
            else:
                contexts = load_picks_for_question(user_input, today=today)
                if not contexts:
                    console.print("No picks matched. Try /pick <id> or different keywords.")
                    continue
                answer = build_answer_from_pick(contexts[0], question=user_input)
                open_ctx = contexts[0]

        try:
            prose = llm.phrase(answer, history=tuple(history))
            sanitized = sanitize(prose, answer.numeric_facts)
        except LLMUnavailable:
            sanitized = None
        out = format_qa_text(answer, sanitized)
        console.print(out)
        if sanitized is not None and not sanitized.discarded:
            history.append((user_input, sanitized.prose))
        else:
            history.append((user_input, "[unavailable]"))
        if len(history) > 6:
            history.pop(0)


def main() -> None:
    app()


if __name__ == "__main__":
    main()

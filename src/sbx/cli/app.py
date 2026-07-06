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
from sbx.pipelines.backfill_ufc import backfill_ufc
from sbx.train.walk_forward import load_training_data, walk_forward_split, train_lgbm
from sbx.train.ufc_train import train_ufc_lgbm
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


@app.command("stats-ufc")
def stats_ufc_cmd(
    name: str = typer.Argument(..., help="Fighter name (partial match OK)"),
    last: int = typer.Option(5, "--last", "-n", help="Show last N bouts"),
) -> None:
    """Show a UFC fighter's recent form stats from DB."""
    _setup()
    from sqlalchemy import select, or_
    from sbx.data.schema import Bout, BoutResult, BoutStats, Fighter

    name_low = name.lower().strip()
    with session_scope() as s:
        # Fuzzy name search
        fighters = list(s.scalars(select(Fighter)))
        matches = [f for f in fighters if name_low in f.name.lower()]
        if not matches:
            console.print(f"[red]No fighter found matching '{name}'.[/]")
            return
        if len(matches) > 1:
            console.print(f"Multiple matches: {', '.join(f.name for f in matches[:5])}")
            console.print(f"Using: [bold]{matches[0].name}[/bold]")
        fighter = matches[0]

        console.print(f"\n[bold]{fighter.name}[/bold]")
        if fighter.weight_class:
            console.print(f"  Division:  {fighter.weight_class}")
        if fighter.reach_in:
            console.print(f"  Reach:     {fighter.reach_in}\"")
        if fighter.stance:
            console.print(f"  Stance:    {fighter.stance}")
        if fighter.height_in:
            ft, inc = divmod(int(fighter.height_in), 12)
            console.print(f"  Height:    {ft}'{inc}\"")
        console.print()

        bouts = list(s.scalars(
            select(Bout)
            .where(or_(Bout.fighter_a_id == fighter.id, Bout.fighter_b_id == fighter.id))
            .where(Bout.status == "completed")
            .order_by(Bout.event_date.desc())
            .limit(last)
        ))

        if not bouts:
            console.print("  No completed bouts in DB yet.")
            return

        console.print(f"  Last {min(last, len(bouts))} bouts:")
        console.print(f"  {'Date':<12}  {'Event':<30}  {'Opp':<22}  Res  Method")
        for bout in bouts:
            opp_id = bout.fighter_b_id if bout.fighter_a_id == fighter.id else bout.fighter_a_id
            opp = s.get(Fighter, opp_id)
            opp_name = opp.name if opp else f"#{opp_id}"
            result = s.scalar(select(BoutResult).where(BoutResult.bout_id == bout.id))
            if result:
                res = "W" if result.winner_id == fighter.id else ("D" if result.winner_id is None else "L")
                method = result.method or "—"
            else:
                res, method = "?", "—"
            color = "green" if res == "W" else ("red" if res == "L" else "yellow")
            date_str = bout.event_date.strftime("%Y-%m-%d")
            event_short = bout.event_name[:29] if bout.event_name else "—"
            console.print(
                f"  {date_str:<12}  {event_short:<30}  {opp_name:<22}  "
                f"[{color}]{res}[/{color}]    {method}"
            )

        # Aggregate stats over last N bouts
        stats_rows = []
        for bout in bouts:
            st = s.scalar(select(BoutStats).where(
                BoutStats.bout_id == bout.id, BoutStats.fighter_id == fighter.id
            ))
            if st:
                stats_rows.append(st)

        if stats_rows:
            console.print()
            total_landed = sum(s.sig_strikes_landed or 0 for s in stats_rows)
            total_att = sum(s.sig_strikes_attempted or 0 for s in stats_rows)
            total_td = sum(s.takedowns_landed or 0 for s in stats_rows)
            total_td_att = sum(s.takedowns_attempted or 0 for s in stats_rows)
            total_ctrl = sum(s.ctrl_seconds or 0 for s in stats_rows)
            n = len(stats_rows)
            sig_acc = f"{total_landed/total_att:.0%}" if total_att else "—"
            td_acc = f"{total_td/total_td_att:.0%}" if total_td_att else "—"
            ctrl_avg = f"{total_ctrl//n}s" if n else "—"
            console.print(f"  Avg sig acc: {sig_acc}  TD acc: {td_acc}  Ctrl avg: {ctrl_avg}")


@app.command("evaluate-ufc")
def evaluate_ufc_cmd(
    date_from: str = typer.Option(..., "--from", help="Start date YYYY-MM-DD"),
    date_to: str = typer.Option(..., "--to", help="End date YYYY-MM-DD"),
    model_version: Optional[str] = typer.Option(None, "--model-version", "-m"),
    show_artifact: bool = typer.Option(False, "--artifact", help="Also show training artifact metrics"),
) -> None:
    """Evaluate graded UFC recommendations and show calibration + ROI."""
    _setup()
    from sbx.evaluation.report import build_ufc_evaluation_report
    from sbx.reporting.formatter import format_ufc_evaluation_text

    df = date.fromisoformat(date_from)
    dt = date.fromisoformat(date_to)

    console.print(f"Building UFC evaluation report {df} -> {dt}...")
    report = build_ufc_evaluation_report(df, dt, model_version=model_version)
    console.print(format_ufc_evaluation_text(report))

    if show_artifact and model_version:
        import json as _json
        from pathlib import Path as _Path
        meta_path = _Path("models") / model_version / "metadata.json"
        if meta_path.exists():
            with open(meta_path) as f:
                meta = _json.load(f)
            m = meta.get("moneyline_metrics", {})
            console.print(f"\n[bold]Artifact: {model_version}[/bold]")
            console.print(f"  Brier (test): {m.get('brier_score', 'n/a')}")
            console.print(f"  Prob std:     {m.get('prob_std', 'n/a')}")
            console.print(f"  Train bouts:  {m.get('n_train', 'n/a')}")
            console.print(f"  Test bouts:   {m.get('n_test', 'n/a')}")
            console.print(f"  Date range:   {m.get('train_date_from', '?')} -> {m.get('train_date_to', '?')}")


@app.command("card-ufc")
def card_ufc_cmd(
    date_str: Optional[str] = typer.Option(None, "--date", "-d", help="YYYY-MM-DD (default: today UTC)"),
    no_news: bool = typer.Option(False, "--no-news", help="Skip Google News fetch (faster)"),
) -> None:
    """Show tonight's UFC card: model probs, odds, edge, and news flags."""
    _setup()
    from sbx.data.repo import list_games_for_date
    from sbx.data.schema import Recommendation

    d = _parse_date(date_str)
    console.print(f"[bold]UFC Fight Card — {d.isoformat()}[/bold]")

    with session_scope() as s:
        games = list_games_for_date(s, d, sport="UFC")
        if not games:
            console.print("  No UFC bouts found for this date. Run `sbx ingest --sport UFC` first.")
            return

        game_ids = [g.id for g in games]
        game_map = {g.id: g for g in games}

        # Pull recommended picks for these games
        rec_map: dict[int, list[Recommendation]] = {g.id: [] for g in games}
        for r in (
            s.query(Recommendation)
            .filter(
                Recommendation.game_id.in_(game_ids),
                Recommendation.sport == "UFC",
            )
            .order_by(Recommendation.edge.desc())
            .all()
        ):
            rec_map[r.game_id].append(r)

    fighter_names: list[str] = []
    for g in games:
        fighter_names.append(g.home_team)
        fighter_names.append(g.away_team)

    # Fetch news signals in parallel (if not skipped)
    news_signals: dict[str, object] = {}
    if not no_news:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        from sbx.qa.news_analyzer import fetch_and_analyze
        console.print(f"  Fetching news for {len(fighter_names)} fighters...", end="\r")
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = {pool.submit(fetch_and_analyze, name): name for name in fighter_names}
            for fut in as_completed(futures):
                name = futures[fut]
                try:
                    news_signals[name] = fut.result()
                except Exception:
                    pass
        console.print("                                              ", end="\r")

    for g in games:
        fa, fb = g.home_team, g.away_team
        recs = rec_map.get(g.id, [])

        # Find model prob from recs if available
        home_rec = next((r for r in recs if r.side == "home"), None)
        away_rec = next((r for r in recs if r.side == "away"), None)

        fa_prob = f"{home_rec.model_prob:.1%}" if home_rec else "—"
        fb_prob = f"{away_rec.model_prob:.1%}" if away_rec else "—"
        fa_price = f"{home_rec.price_american:+d}" if home_rec else "—"
        fb_price = f"{away_rec.price_american:+d}" if away_rec else "—"
        fa_edge = f"{home_rec.edge:+.3f}" if home_rec else "—"
        fb_edge = f"{away_rec.edge:+.3f}" if away_rec else "—"
        fa_tier = f"[{home_rec.tier}]" if home_rec else ""
        fb_tier = f"[{away_rec.tier}]" if away_rec else ""

        console.rule()
        console.print(f"  [bold]{fa}[/bold] vs [bold]{fb}[/bold]")
        console.print(
            f"  {'Fighter':<22}  {'Model%':>7}  {'Odds':>7}  {'Edge':>7}  Tier"
        )
        console.print(
            f"  {fa:<22}  {fa_prob:>7}  {fa_price:>7}  {fa_edge:>7}  {fa_tier}"
        )
        console.print(
            f"  {fb:<22}  {fb_prob:>7}  {fb_price:>7}  {fb_edge:>7}  {fb_tier}"
        )

        # News flags
        if not no_news:
            for name in (fa, fb):
                sig = news_signals.get(name)
                if sig and sig.risk_flags:  # type: ignore[union-attr]
                    flags_str = ", ".join(sig.risk_flags)  # type: ignore[union-attr]
                    color = "red" if sig.has_risks else "green"  # type: ignore[union-attr]
                    console.print(
                        f"  [yellow]News ({name}):[/yellow] [{color}]{flags_str}[/{color}]"
                    )
                    if sig.summary:  # type: ignore[union-attr]
                        console.print(f"    {sig.summary}")  # type: ignore[union-attr]

        if not recs:
            console.print("  [dim](No model picks — run `sbx recommend-ufc` first)[/dim]")


@app.command("news-ufc")
def news_ufc_cmd(
    fighter: str = typer.Argument(..., help="Fighter name to look up"),
    raw: bool = typer.Option(False, "--raw", help="Show raw headlines instead of analysis"),
) -> None:
    """Fetch Google News headlines for a UFC fighter and analyze with Ollama."""
    _setup()
    from sbx.providers.news_rss import fetch_fighter_news
    from sbx.qa.news_analyzer import fetch_and_analyze

    console.print(f"Fetching news for [bold]{fighter}[/bold]...")
    if raw:
        items = fetch_fighter_news(fighter)
        if not items:
            console.print("  No headlines found.")
            return
        for item in items:
            pub = item.published_at.strftime("%Y-%m-%d") if item.published_at else "??"
            console.print(f"  [{pub}] [cyan]{item.title}[/cyan] — {item.source}")
    else:
        signal = fetch_and_analyze(fighter)
        if signal.risk_flags:
            flags_str = ", ".join(f"[yellow]{f}[/yellow]" for f in signal.risk_flags)
            console.print(f"  Risk flags: {flags_str}")
        else:
            console.print("  Risk flags: none")
        color = {"positive": "green", "negative": "red"}.get(signal.sentiment, "white")
        console.print(f"  Sentiment: [{color}]{signal.sentiment}[/{color}]  Confidence: {signal.confidence}")
        if signal.summary:
            console.print(f"  Summary: {signal.summary}")
        console.print(f"  Headlines checked: {signal.headlines_used}")


@app.command("recommend-ufc")
def recommend_ufc_cmd(
    date_str: Optional[str] = typer.Option(None, "--date", "-d", help="YYYY-MM-DD (default: today UTC)"),
    model_version: Optional[str] = typer.Option(None, "--model-version", "-m"),
) -> None:
    """Run UFC moneyline model and produce fight recommendations for a date."""
    _setup()
    from sbx.pipelines.recommend_ufc import recommend_ufc_day
    from sbx.pipelines.parlay_ufc import build_ufc_parlays_for_date
    d = _parse_date(date_str)
    console.print(f"Running UFC recommendations for {d.isoformat()}...")
    result = recommend_ufc_day(d, model_version=model_version)
    console.print(
        f"[green]Done.[/] {result.approved} proposed, {result.rejected} rejected "
        f"({result.total_evaluated} evaluated, "
        f"{result.skipped_no_fighter} no-fighter-match, "
        f"{result.skipped_no_odds} no-odds)."
    )
    if result.errors:
        for e in result.errors:
            console.print(f"[yellow]Warning:[/] {e}")
    pr = build_ufc_parlays_for_date(d)
    console.print(f"Parlays: {pr.parlays_persisted} built.")


@app.command()
def show(
    date_str: Optional[str] = typer.Option(None, "--date", "-d", help="YYYY-MM-DD (default: today UTC)"),
    format_type: str = typer.Option("text", "--format", "-f", help="text|json"),
    sport: str = typer.Option("MLB", "--sport", "-s", help="MLB | UFC | all"),
) -> None:
    """Display recommendations for a date."""
    _setup()
    d = _parse_date(date_str)
    with session_scope() as s:
        from sbx.data.repo import list_games_for_date
        if sport.lower() == "all":
            games = list_games_for_date(s, d, sport="MLB") + list_games_for_date(s, d, sport="UFC")
        else:
            games = list_games_for_date(s, d, sport=sport.upper())
        game_ids = [g.id for g in games]
        if not game_ids:
            console.print("No games found for this date.")
            return
        recs_raw = (
            s.query(Recommendation)
            .filter(
                Recommendation.game_id.in_(game_ids),
                Recommendation.status.in_(["proposed", "settled"]),
            )
            .order_by(Recommendation.edge.desc())
            .all()
        )
        if not recs_raw:
            console.print("No recommendations found for this date.")
            return
        # Deduplicate by (game_id, market, side, line) — keep highest-edge entry
        # (OddsAPI returns one quote per bookmaker, each generating a separate rec).
        seen: set[tuple] = set()
        recs = []
        for r in recs_raw:
            key = (r.game_id, r.market, r.side, r.line)
            if key not in seen:
                seen.add(key)
                recs.append(r)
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
                "result": r.result,
                "realized_units": r.realized_units,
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
    force: bool = typer.Option(False, "--force", help="Wipe and recompute features even for already-backfilled dates"),
) -> None:
    """Backfill historical MLB schedule, results, and features (no odds)."""
    _setup()
    df = date.fromisoformat(date_from)
    dt = date.fromisoformat(date_to)
    if force:
        console.print(f"[yellow]Force mode:[/] wiping and recomputing features for MLB {df} → {dt}...")
    else:
        console.print(f"Backfilling MLB {df} → {dt}  (Ctrl-C to checkpoint and stop)...")
    result = backfill_mlb_range(df, dt, force=force)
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
def backfill_ufc_cmd(
    from_year: int = typer.Option(2018, "--from-year", help="First year to scrape (default 2018)"),
    force: bool = typer.Option(False, "--force", help="Re-scrape bouts already in DB"),
) -> None:
    """Scrape UFC historical bouts from UFCStats.com (2018-present)."""
    _setup()
    console.print(f"Scraping UFC events from {from_year}→present (Ctrl-C to checkpoint)...")
    result = backfill_ufc(from_year=from_year, force=force)
    console.print(
        f"[green]Done.[/] {result.events_processed} events, "
        f"{result.bouts_stored} bouts, "
        f"{result.fighters_stored} fighter upserts."
    )
    if result.errors:
        console.print(f"[yellow]{len(result.errors)} error(s):[/]")
        for e in result.errors[:10]:
            console.print(f"  {e}")


@app.command("ingest-ufc")
def ingest_ufc_cmd(
    full: bool = typer.Option(False, "--full", help="Scrape from 2018 instead of current year only"),
    window: int = typer.Option(7, "--window", "-w", help="Days ahead to capture upcoming fights (default 7)"),
) -> None:
    """Incremental UFC data collection: scrape recent UFCStats events + fetch upcoming card odds."""
    _setup()
    from datetime import datetime as _dt, timezone as _tz
    from sbx.pipelines.backfill_ufc import backfill_ufc
    from sbx.pipelines.ingest_mlb import ingest_ufc_upcoming

    from_year = 2018 if full else _dt.now(tz=_tz.utc).year

    console.print(f"Scraping UFC events from {from_year} onwards...")
    ufc_res = backfill_ufc(from_year=from_year, force=False)
    console.print(
        f"  UFCStats: {ufc_res.events_processed} events, "
        f"{ufc_res.bouts_stored} bouts stored."
    )
    if ufc_res.errors:
        for e in ufc_res.errors[:5]:
            console.print(f"  [yellow]warn:[/] {e}")

    console.print(f"Fetching upcoming UFC fights + odds (next {window} days)...")
    try:
        odds_res = ingest_ufc_upcoming(window_days=window)
        console.print(
            f"  OddsAPI: {odds_res.games_stored} fights stored, "
            f"{odds_res.odds_stored} odds lines."
        )
        if odds_res.errors:
            for e in odds_res.errors[:5]:
                console.print(f"  [yellow]warn:[/] {e}")
    except Exception as e:
        console.print(f"  [yellow]OddsAPI warn:[/] {e}")


@app.command()
def train(
    date_from: str = typer.Option(..., "--from", help="Training data start YYYY-MM-DD"),
    date_to: str = typer.Option(..., "--to", help="Training data end YYYY-MM-DD"),
    model_version: str = typer.Option("wave2-lgbm-v1", "--model-version", help="Artifact version tag"),
    force_promote: bool = typer.Option(False, "--force-promote", help="Save artifacts even if promotion gate fails"),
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
    result = train_lgbm(ds, model_version, force_promote=force_promote)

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


@app.command("train-ufc")
def train_ufc_cmd(
    date_from: str = typer.Option(..., "--from", help="Training data start YYYY-MM-DD"),
    date_to: str = typer.Option(..., "--to", help="Training data end YYYY-MM-DD"),
    model_version: str = typer.Option("ufc-lgbm-v1", "--model-version", help="Artifact version tag"),
    force_promote: bool = typer.Option(False, "--force-promote", help="Save artifacts even if gate fails"),
    tune: bool = typer.Option(False, "--tune", help="Run Optuna hyperparameter search before training"),
    tune_trials: int = typer.Option(60, "--tune-trials", help="Number of Optuna trials"),
) -> None:
    """Train UFC LightGBM moneyline model on backfilled historical bouts."""
    _setup()
    from sbx.train.ufc_train import train_ufc_lgbm, tune_ufc_lgbm
    df = date.fromisoformat(date_from)
    dt = date.fromisoformat(date_to)

    lgbm_params = None
    if tune:
        console.print(f"Running Optuna tuning ({tune_trials} trials)...")
        lgbm_params = tune_ufc_lgbm(df, dt, n_trials=tune_trials)
        console.print(f"Best params: {lgbm_params}")

    console.print(f"Training UFC model {model_version} on {df} → {dt}...")
    try:
        result = train_ufc_lgbm(df, dt, model_version, force_promote=force_promote, lgbm_params=lgbm_params)
    except ValueError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(code=1)

    brier = result.moneyline_metrics.get("brier_score", 0)
    std = result.moneyline_metrics.get("prob_std", 0)
    n_train = result.moneyline_metrics.get("n_train", 0)
    n_test = result.moneyline_metrics.get("n_test", 0)
    console.print(
        f"[green]Done.[/] Brier={brier:.4f}  prob_std={std:.4f}  "
        f"n_train={n_train}  n_test={n_test}"
    )
    if result.promoted:
        console.print(f"[green]PROMOTED → models/{model_version}/moneyline.pkl[/]")
    else:
        console.print("[red]PROMOTION FAILED — artifacts NOT saved.[/]")
        for f in result.promotion_failures:
            console.print(f"  [yellow]✗[/] {f}")
        raise typer.Exit(code=1)


@app.command("train-mlb")
def train_mlb_cmd(
    date_from: str = typer.Option(..., "--from", help="Training data start YYYY-MM-DD"),
    date_to: str = typer.Option(..., "--to", help="Training data end YYYY-MM-DD"),
    model_version: str = typer.Option("mlb-lgbm-v1", "--model-version", help="Artifact version tag"),
    force_promote: bool = typer.Option(False, "--force-promote", help="Save artifacts even if gate fails"),
    tune: bool = typer.Option(False, "--tune", help="Run Optuna hyperparameter search before training"),
    tune_trials: int = typer.Option(60, "--tune-trials", help="Number of Optuna trials per model"),
) -> None:
    """Train real MLB LightGBM moneyline + totals models on historical data."""
    _setup()
    from sbx.train.walk_forward import train_mlb_lgbm, tune_mlb_lgbm
    df = date.fromisoformat(date_from)
    dt = date.fromisoformat(date_to)

    lgbm_ml_params = None
    lgbm_tot_params = None
    if tune:
        console.print(f"Running Optuna tuning ({tune_trials} trials each)...")
        lgbm_ml_params, lgbm_tot_params = tune_mlb_lgbm(df, dt, n_trials=tune_trials)
        console.print(f"Best ML params:  {lgbm_ml_params}")
        console.print(f"Best tot params: {lgbm_tot_params}")

    console.print(f"Training MLB model {model_version} on {df} → {dt}...")
    try:
        result = train_mlb_lgbm(
            df, dt, model_version,
            force_promote=force_promote,
            lgbm_ml_params=lgbm_ml_params,
            lgbm_tot_params=lgbm_tot_params,
        )
    except ValueError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(code=1)

    brier = result.moneyline_metrics.get("brier_score", 0)
    cal_brier = result.moneyline_metrics.get("calibrated_brier", 0)
    tot_rmse = result.totals_metrics.get("rmse", 0)
    n_train = result.moneyline_metrics.get("n_train", 0)
    n_test = result.moneyline_metrics.get("n_test", 0)
    console.print(
        f"[green]Moneyline:[/] Brier={brier:.4f}  cal_brier={cal_brier:.4f}  "
        f"n_train={n_train}  n_test={n_test}"
    )
    console.print(f"[green]Totals:[/]    RMSE={tot_rmse:.4f}")
    if result.promoted:
        console.print(f"[green]PROMOTED → models/{model_version}/[/]")
    else:
        console.print("[red]PROMOTION FAILED — artifacts NOT saved.[/]")
        for f in result.promotion_failures:
            console.print(f"  [yellow]✗[/] {f}")
        raise typer.Exit(code=1)


@app.command("train-ufc")
def train_ufc_cmd(
    date_from: str = typer.Option(..., "--from", help="Training data start YYYY-MM-DD"),
    date_to: str = typer.Option(..., "--to", help="Training data end YYYY-MM-DD"),
    model_version: str = typer.Option("ufc-v5-20260507", "--model-version", help="Artifact version tag"),
    force_promote: bool = typer.Option(False, "--force-promote", help="Save artifacts even if gate fails"),
    mov: bool = typer.Option(True, "--mov/--no-mov", help="Also train method-of-victory model"),
) -> None:
    """Train UFC moneyline model (+ optional method-of-victory model)."""
    _setup()
    from sbx.train.ufc_train import train_ufc_lgbm, train_ufc_mov_lgbm
    df = date.fromisoformat(date_from)
    dt = date.fromisoformat(date_to)

    console.print(f"Training UFC moneyline model {model_version} on {df} → {dt}...")
    try:
        result = train_ufc_lgbm(df, dt, model_version, force_promote=force_promote)
    except ValueError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(code=1)

    brier = result.moneyline_metrics.get("brier_score", 0)
    prob_std = result.moneyline_metrics.get("prob_std", 0)
    n_train = result.moneyline_metrics.get("n_train", 0)
    n_test = result.moneyline_metrics.get("n_test", 0)
    console.print(f"[green]Moneyline:[/] Brier={brier:.4f}  prob_std={prob_std:.4f}  n_train={n_train}  n_test={n_test}")
    if result.promoted:
        console.print(f"[green]PROMOTED → models/{model_version}/[/]")
    else:
        console.print("[red]PROMOTION FAILED — moneyline artifacts NOT saved.[/]")
        for f in result.promotion_failures:
            console.print(f"  [yellow]✗[/] {f}")
        if not force_promote:
            raise typer.Exit(code=1)

    if mov and result.promoted:
        console.print("Training UFC method-of-victory model...")
        try:
            mov_metrics = train_ufc_mov_lgbm(df, dt, model_version, force_promote=force_promote)
            logloss = mov_metrics.get("logloss", 0)
            acc = mov_metrics.get("accuracy", 0)
            dist = mov_metrics.get("test_label_dist", {})
            console.print(
                f"[green]MoV:[/] logloss={logloss:.4f}  accuracy={acc:.1%}  "
                f"label_dist={dist}"
            )
            console.print(f"[green]MoV artifact saved → models/{model_version}/method.pkl[/]")
        except Exception as e:
            console.print(f"[yellow]MoV training failed (moneyline still saved): {e}[/]")


@app.command("drift-check")
def drift_check_cmd(
    sport: str = typer.Option("all", "--sport", "-s", help="MLB | UFC | all"),
    window: int = typer.Option(30, "--window", "-n", help="Rolling window of graded picks"),
) -> None:
    """Compare rolling live Brier against model test-set Brier to detect drift."""
    _setup()
    from sbx.evaluation.drift import check_model_drift
    from sbx.evaluation.retrain_trigger import check_retrain_needed
    from sbx.core.config import get_settings
    from sbx.pipelines.recommend_mlb import _MODEL_VERSION as MLB_MV
    from sbx.pipelines.recommend_ufc import _UFC_MODEL_VERSION as UFC_MV

    s_cfg = get_settings()
    targets = []
    if sport.lower() in ("mlb", "all"):
        targets.append(("MLB", MLB_MV, s_cfg.retrain_threshold_mlb))
    if sport.lower() in ("ufc", "all"):
        targets.append(("UFC", UFC_MV, s_cfg.retrain_threshold_ufc))

    for sp, mv, threshold in targets:
        report = check_model_drift(mv, sport=sp, window=window,
                                   warn_threshold=s_cfg.drift_warn_threshold,
                                   alert_threshold=s_cfg.drift_alert_threshold)
        retrain = check_retrain_needed(sp, mv, threshold)

        status_color = {"ok": "green", "warn": "yellow", "alert": "red", "insufficient": "dim"}.get(
            report.status, "white"
        )
        console.print(f"\n[bold]{sp}[/bold]  model={mv}")
        if report.status == "insufficient":
            console.print(
                f"  [{status_color}]Drift: insufficient data[/] "
                f"({report.n_live}/{window} graded picks needed)"
            )
        else:
            sign = "+" if report.delta_pct >= 0 else ""
            console.print(
                f"  [{status_color}]Drift: {report.status.upper()}[/]  "
                f"test_brier={report.test_brier:.4f}  "
                f"live_brier={report.live_brier:.4f}  "
                f"delta={sign}{report.delta_pct:.1f}%  "
                f"(n={report.n_live})"
            )

        if retrain.train_cutoff:
            rt_color = "red" if retrain.triggered else "green"
            console.print(
                f"  [{rt_color}]Retrain: {'NEEDED' if retrain.triggered else 'ok'}[/]  "
                f"new_graded={retrain.new_graded}/{threshold}  "
                f"since_cutoff={retrain.train_cutoff}"
            )
            if retrain.triggered:
                console.print(
                    f"  [yellow]Run: sbx train-{sp.lower()} --from {retrain.train_cutoff} --to <today>[/]"
                    if not s_cfg.auto_retrain else
                    "  [yellow]Auto-retrain will fire on next grade run (SBX_AUTO_RETRAIN=true).[/]"
                )
        else:
            console.print("  [dim]Retrain: no artifact metadata found.[/dim]")
    console.print()


@app.command("compute-elo-mlb")
def compute_elo_mlb_cmd() -> None:
    """Recompute MLB team Elo ratings from all settled game results."""
    _setup()
    from sbx.features.elo_mlb import compute_all_team_elo
    console.print("Recomputing MLB team Elo from all historical results...")
    elos = compute_all_team_elo(verbose=True)
    if not elos:
        console.print("[yellow]No settled games found.[/]")
        return
    top = sorted(elos.items(), key=lambda x: -x[1])[:15]
    console.print(f"\n[bold]Top 15 teams by Elo ({len(elos)} total):[/]")
    for rank, (team, elo) in enumerate(top, 1):
        bar = "█" * int((elo - 1400) / 10)
        console.print(f"  {rank:>2}. {team:<6} {elo:>7.1f}  {bar}")
    console.print(f"\n[green]Done.[/] {len(elos)} teams rated.")


@app.command("model-info")
def model_info_cmd(
    sport: str = typer.Option("all", "--sport", "-s", help="MLB | UFC | all"),
) -> None:
    """Show active model versions, training metrics, and promotion status."""
    _setup()
    from pathlib import Path
    import json as _json

    models_dir = Path("models")
    if not models_dir.exists():
        console.print("[yellow]No models/ directory found.[/]")
        return

    targets = []
    if sport.lower() in ("mlb", "all"):
        from sbx.pipelines.recommend_mlb import _MODEL_VERSION as MLB_MV
        targets.append(("MLB", MLB_MV))
    if sport.lower() in ("ufc", "all"):
        from sbx.pipelines.recommend_ufc import _UFC_MODEL_VERSION as UFC_MV
        targets.append(("UFC", UFC_MV))

    for sp, mv in targets:
        console.print(f"\n[bold]{sp} — active model: {mv}[/]")
        meta_path = models_dir / mv / "metadata.json"
        if not meta_path.exists():
            console.print(f"  [red]No artifact found at models/{mv}/[/]")
            continue
        with open(meta_path) as f:
            meta = _json.load(f)
        console.print(f"  Created:   {meta.get('created_at_utc', 'unknown')[:19]}")
        ml_m = meta.get("moneyline_metrics", {})
        console.print(
            f"  Moneyline: brier={ml_m.get('brier_score', '?')}  "
            f"cal_brier={ml_m.get('calibrated_brier', ml_m.get('brier_score', '?'))}  "
            f"prob_std={ml_m.get('prob_std', '?')}  "
            f"n_train={ml_m.get('n_train', '?')}"
        )
        tot_m = meta.get("totals_metrics", {})
        if tot_m:
            console.print(f"  Totals:    rmse={tot_m.get('rmse', '?')}")
        feat_count = len(meta.get("feature_keys", []))
        console.print(f"  Features:  {feat_count}")
        console.print(f"  Promoted:  {meta.get('promoted', False)}")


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

    # Retrain check — inform operator when enough picks have accumulated
    from sbx.evaluation.retrain_trigger import maybe_retrain
    from sbx.pipelines.recommend_mlb import _MODEL_VERSION as _MLB_MV
    s_cfg = get_settings()
    chk = maybe_retrain("MLB", _MLB_MV, s_cfg.retrain_threshold_mlb, auto=s_cfg.auto_retrain)
    if chk.triggered:
        console.print(
            f"[yellow bold]Retrain suggested (MLB):[/] {chk.new_graded} new graded picks "
            f"since {chk.train_cutoff} (threshold: {chk.threshold}). "
            f"Run `sbx train` to retrain."
        )
    else:
        console.print(
            f"[dim]Retrain check (MLB): {chk.new_graded}/{chk.threshold} graded since {chk.train_cutoff}[/dim]"
        )


@app.command("grade-ufc")
def grade_ufc_cmd(
    date_from: str = typer.Option(..., "--from", help="Start date YYYY-MM-DD"),
    date_to: str = typer.Option(..., "--to", help="End date YYYY-MM-DD"),
) -> None:
    """Grade UFC recommendations against BoutResult outcomes."""
    _setup()
    from sbx.evaluation.ufc_grader import grade_ufc_recommendations
    df = date.fromisoformat(date_from)
    dt = date.fromisoformat(date_to)
    console.print(f"Grading UFC recommendations from {df} to {dt}...")
    result = grade_ufc_recommendations(df, dt)
    console.print(
        f"[green]UFC graded:[/] {result.total} "
        f"({result.hits}W  {result.misses}L  {result.voids}V  "
        f"{result.skipped} pending/skipped)."
    )

    # Retrain check
    from sbx.evaluation.retrain_trigger import maybe_retrain
    from sbx.pipelines.recommend_ufc import _UFC_MODEL_VERSION
    s_cfg = get_settings()
    chk = maybe_retrain("UFC", _UFC_MODEL_VERSION, s_cfg.retrain_threshold_ufc, auto=s_cfg.auto_retrain)
    if chk.triggered:
        console.print(
            f"[yellow bold]Retrain suggested (UFC):[/] {chk.new_graded} new graded picks "
            f"since {chk.train_cutoff} (threshold: {chk.threshold}). "
            f"Run `sbx train-ufc` to retrain."
        )
    else:
        console.print(
            f"[dim]Retrain check (UFC): {chk.new_graded}/{chk.threshold} graded since {chk.train_cutoff}[/dim]"
        )


@app.command()
def regrade(
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Report what would change without writing anything to the database.",
    ),
) -> None:
    """Re-derive tainted historical stored quantities across the whole record.

    Recomputes devigged fair probabilities / edge-vs-fair / EV from the
    STORED odds quotes using the corrected Shin devig math, and re-grades
    outcomes (straights and parlays) under the corrected sportsbook grading
    rules (moneyline settles once official; a parlay with a pushed/voided
    leg pays the re-priced reduced parlay instead of a full push/void).

    Every value this command overwrites is snapshotted into the
    ``regrade_audit`` table first, so the change is reversible and
    auditable. Run once after upgrading if you have an existing database
    with recommendations/parlays graded under the old math or old rules.
    """
    _setup()
    from sbx.evaluation.regrade import run_regrade

    console.print(
        "[bold]sbx regrade[/]  "
        + ("[yellow](dry run — no changes will be written)[/]" if dry_run else "[red](writing changes)[/]")
    )
    summary = run_regrade(dry_run=dry_run)

    console.print()
    console.print(f"  Recommendations examined:   {summary.n_recs_examined}")
    console.print(f"  Recommendations touched:    {summary.n_recs_touched}")
    console.print(f"  Grades changed (straights): {summary.n_grades_changed}")
    if summary.n_recs_no_paired_odds:
        console.print(
            f"  [dim]No paired odds quote found (fair prob/edge/ev left as-is): "
            f"{summary.n_recs_no_paired_odds}[/dim]"
        )
    console.print()
    console.print(f"  Parlays examined:           {summary.n_parlays_examined}")
    console.print(f"  Parlays touched:            {summary.n_parlays_touched}")
    console.print(f"  Grades changed (parlays):   {summary.n_parlays_grade_changed}")
    console.print()

    def _fmt_rate(r: float | None) -> str:
        return f"{r:.1%}" if r is not None else "n/a"

    before, after = summary.hit_rate_before, summary.hit_rate_after
    delta = ""
    if before is not None and after is not None:
        sign = "+" if after >= before else ""
        delta = f"  ({sign}{(after - before) * 100:.2f}pp)"
    console.print(f"  Hit rate before: {_fmt_rate(before)}")
    console.print(f"  Hit rate after:  {_fmt_rate(after)}{delta}")

    if dry_run:
        console.print(
            f"\n[yellow]Dry run — no changes were written. "
            f"{len(summary.changes)} field(s) would change across "
            f"{summary.n_recs_touched + summary.n_parlays_touched} record(s). "
            f"Re-run without --dry-run to apply.[/yellow]"
        )
    else:
        console.print(
            f"\n[green]Done.[/] {len(summary.changes)} field(s) changed across "
            f"{summary.n_recs_touched + summary.n_parlays_touched} record(s). "
            f"Previous values snapshotted to regrade_audit."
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


@app.command("bankroll")
def bankroll_cmd(
    sport: Optional[str] = typer.Option(None, "--sport", "-s", help="MLB | UFC (default: all)"),
    date_from_str: Optional[str] = typer.Option(None, "--from", help="YYYY-MM-DD"),
    date_to_str: Optional[str] = typer.Option(None, "--to", help="YYYY-MM-DD"),
) -> None:
    """Running bankroll P&L from all graded bets."""
    _setup()
    from sbx.bankroll import compute_bankroll

    df = _parse_date(date_from_str) if date_from_str else None
    dt = _parse_date(date_to_str) if date_to_str else None
    snap = compute_bankroll(sport=sport, date_from=df, date_to=dt)

    unit = snap.unit_size
    color = "green" if snap.units_pnl > 0 else ("red" if snap.units_pnl < 0 else "yellow")

    console.print()
    console.rule("[bold]BANKROLL[/bold]")
    console.print(f"  Starting:  ${snap.starting:>10,.2f}  (unit = ${unit:.2f})")
    console.print(f"  Current:   [bold {color}]${snap.current_bankroll:>10,.2f}[/bold {color}]"
                  f"  ({snap.units_pnl:+.2f}u  /  ${snap.cash_pnl:+,.2f})")
    console.print()
    console.print(f"  Bets:      {snap.total_bets:>4d}  "
                  f"W={snap.wins}  L={snap.losses}  P/V={snap.pushes}")
    console.print(f"  Staked:    {snap.units_staked:.1f}u  (${snap.cash_staked:,.2f})")
    console.print(f"  ROI:       [bold {color}]{snap.roi_pct:+.2f}%[/bold {color}]")
    console.print()
    if snap.current_win_streak:
        console.print(f"  Win streak:  {snap.current_win_streak}  (max {snap.max_win_streak})")
    if snap.current_loss_streak:
        console.print(f"  Loss streak: {snap.current_loss_streak}  (max {snap.max_loss_streak})")
    if snap.by_sport:
        console.print()
        console.print("  BY SPORT")
        for sp, bd in sorted(snap.by_sport.items()):
            c = "green" if bd.units_pnl > 0 else ("red" if bd.units_pnl < 0 else "yellow")
            console.print(
                f"    {bd.sport:<6}  {bd.bets:>4d} bets  "
                f"W={bd.wins} L={bd.losses}  "
                f"staked={bd.units_staked:.1f}u  "
                f"P&L=[{c}]{bd.units_pnl:+.2f}u[/{c}]  "
                f"ROI=[{c}]{bd.roi_pct:+.1f}%[/{c}]"
            )
    console.print()


history_app = typer.Typer(help="Browse historical data.")
app.add_typer(history_app, name="history")

models_app = typer.Typer(help="Manage LightGBM model artifacts.")
app.add_typer(models_app, name="models")


@models_app.command("migrate")
def models_migrate_cmd() -> None:
    """Convert legacy .pkl model artifacts to the native text/JSON format.

    Writes the native files (LightGBM text model + JSON calibrator/meta)
    alongside each existing .pkl — nothing is deleted. Once you've confirmed
    the migrated artifacts load and recommend correctly, delete the .pkl
    files manually.
    """
    _setup()
    from sbx.models.registry import _MODELS_DIR, migrate_all_artifacts

    console.print(f"Scanning {_MODELS_DIR} for legacy .pkl artifacts...")
    results = migrate_all_artifacts()
    if not results:
        console.print("[green]Nothing to migrate[/] — no legacy .pkl artifacts found.")
        return
    for version, actions in results.items():
        console.print(f"\n[bold]{version}[/bold]")
        for action in actions:
            console.print(f"  [green]OK[/] {action}")
    total = sum(len(a) for a in results.values())
    console.print(
        f"\n[green]Done.[/] {total} artifact(s) migrated across {len(results)} model version(s). "
        f"Original .pkl files left in place — delete manually once verified."
    )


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
        all_ctx = load_picks_for_question(target, today=today)
        if not all_ctx:
            console.print(f"No picks matched '{target}'. Try a rec ID or open-pick keywords.")
            return
        # Show top 5 for keyword queries — full list can be browsed via `sbx show`
        contexts = all_ctx[:5]
        if len(all_ctx) > 5:
            console.print(f"[dim]Showing top 5 of {len(all_ctx)} matches.[/dim]")

    llm_warned = False
    for ctx in contexts:
        question = target if not target.isdigit() else None
        answer = build_answer_from_pick(ctx, question)
        try:
            prose = llm.phrase(answer)
            sanitized = sanitize(prose, answer.numeric_facts)
        except LLMUnavailable:
            sanitized = None
            if not llm_warned:
                from sbx.core.config import get_settings as _gs
                _cfg = _gs()
                console.print(
                    f"[dim]Ollama not reachable at {_cfg.ollama_url}. "
                    f"Run: ollama serve  (model: {_cfg.ollama_model})[/dim]"
                )
                llm_warned = True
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


@app.command()
def daily(
    date_str: Optional[str] = typer.Option(None, "--date", "-d", help="YYYY-MM-DD (default: today UTC)"),
    sport: str = typer.Option("MLB", "--sport", "-s", help="Sport (MLB)"),
) -> None:
    """Run the full daily workflow: ingest → recommend → grade yesterday → show picks.

    Typical morning use: `sbx daily` with no arguments.
    """
    _setup()
    today = _parse_date(date_str)
    yesterday = today - __import__("datetime").timedelta(days=1)

    # --- 0. Bankroll status ---
    from sbx.bankroll import compute_bankroll, effective_bankroll
    _snap = compute_bankroll()
    _eff = effective_bankroll()
    _br_color = "green" if _snap.units_pnl >= 0 else "red"
    console.print(
        f"[bold]Bankroll:[/bold]  ${_snap.current_bankroll:,.2f}  "
        f"([{_br_color}]{_snap.units_pnl:+.2f}u[/{_br_color}])  "
        f"effective Kelly bankroll: ${_eff:,.2f}"
    )
    if _eff == 0.0:
        console.print("[bold red]STOP-LOSS ACTIVE — no new bets will be placed.[/bold red]")
    elif _snap.current_bankroll < 0.70 * _snap.starting:
        console.print("[yellow]Warning: bankroll below 70% — stakes halved.[/yellow]")

    # --- 1. Ingest today's schedule (MLB + UFC) ---
    console.rule(f"[bold]Ingest[/bold]  {today}")
    ingest_result = ingest_sport_day(sport, today)
    console.print(
        f"  MLB: {ingest_result.games_stored} games, {ingest_result.odds_stored} odds."
    )
    if ingest_result.errors:
        for e in ingest_result.errors[:3]:
            console.print(f"  [yellow]warn:[/] {e}")
    # Always try UFC upcoming ingest — captures weekend events when run on any weekday
    try:
        from sbx.pipelines.ingest_mlb import ingest_ufc_upcoming
        ufc_ingest = ingest_ufc_upcoming(window_days=7)
        if ufc_ingest.games_stored or ufc_ingest.odds_stored:
            console.print(
                f"  UFC: {ufc_ingest.games_stored} bouts, {ufc_ingest.odds_stored} odds."
            )
    except Exception as _e:
        console.print(f"  [yellow]UFC ingest warn:[/] {_e}")

    # --- 2. Ingest yesterday's results (MLB + UFC) ---
    console.rule(f"[bold]Results[/bold]  {yesterday}")
    res_result = ingest_results_for_sport(sport, yesterday)
    console.print(
        f"  MLB: {res_result.results_stored} results stored, "
        f"{res_result.games_not_found} not found."
    )
    try:
        ufc_res = ingest_results_for_sport("UFC", yesterday)
        if ufc_res.results_stored or ufc_res.games_not_found:
            console.print(
                f"  UFC: {ufc_res.results_stored} results stored, "
                f"{ufc_res.games_not_found} not found."
            )
    except Exception as _e:
        console.print(f"  [yellow]UFC results warn:[/] {_e}")

    # --- 3. Grade yesterday's picks (all sports) ---
    console.rule(f"[bold]Grade[/bold]  {yesterday}")
    gr = grade_recommendations(yesterday, yesterday)
    console.print(
        f"  MLB: {gr.hits}W {gr.misses}L {gr.pushes}P  "
        f"({gr.total} graded)"
    )
    from sbx.evaluation.parlay_grader import grade_parlays
    pg = grade_parlays(yesterday, yesterday)
    console.print(
        f"  MLB Parlays: {pg.hits}W {pg.misses}L  ({pg.total} graded)"
    )
    from sbx.evaluation.ufc_grader import grade_ufc_recommendations
    ugr = grade_ufc_recommendations(yesterday, yesterday)
    if ugr.total or ugr.skipped:
        console.print(
            f"  UFC: {ugr.hits}W {ugr.misses}L {ugr.voids}V  "
            f"({ugr.total} graded, {ugr.skipped} pending)"
        )

    # --- 4. Generate today's recommendations ---
    console.rule(f"[bold]Recommend[/bold]  {today}")
    rec_result = recommend_mlb_day(today)
    console.print(
        f"  MLB: {rec_result.approved} proposed, {rec_result.rejected} rejected "
        f"({rec_result.total_evaluated} evaluated)."
    )
    if rec_result.errors:
        for e in rec_result.errors[:3]:
            console.print(f"  [yellow]warn:[/] {e}")

    from sbx.pipelines.parlay_mlb import build_parlays_for_date
    pr = build_parlays_for_date(today)
    console.print(f"  Parlays: {pr.parlays_persisted} built.")

    # UFC picks — runs only if fights are scheduled today
    from sbx.pipelines.recommend_ufc import recommend_ufc_day
    from sbx.pipelines.parlay_ufc import build_ufc_parlays_for_date
    from sbx.data.repo import list_games_for_date as _lgfd
    with session_scope() as _s:
        _ufc_games = _lgfd(_s, today, sport="UFC")
    if _ufc_games:
        ufc_result = recommend_ufc_day(today)
        console.print(
            f"  UFC: {ufc_result.approved} proposed, {ufc_result.rejected} rejected "
            f"({ufc_result.total_evaluated} fights, "
            f"{ufc_result.skipped_no_fighter} unmatched, "
            f"{ufc_result.skipped_no_odds} no-odds)."
        )
        if ufc_result.errors:
            for e in ufc_result.errors[:3]:
                console.print(f"  [yellow]warn:[/] {e}")
        ufc_pr = build_ufc_parlays_for_date(today)
        console.print(f"  UFC Parlays: {ufc_pr.parlays_persisted} built.")

    # --- 5. Show today's picks (MLB + UFC) ---
    console.rule(f"[bold]Today's Picks[/bold]  {today}")
    from sbx.data.repo import list_games_for_date
    with session_scope() as s:
        mlb_games = list_games_for_date(s, today, sport="MLB")
        ufc_games_today = list_games_for_date(s, today, sport="UFC")
        all_today = mlb_games + ufc_games_today
        game_ids = [g.id for g in all_today]
        game_map = {g.id: g for g in all_today}
        picks = []
        if game_ids:
            seen: set[tuple] = set()
            for r in (
                s.query(Recommendation)
                .filter(
                    Recommendation.game_id.in_(game_ids),
                    Recommendation.status.in_(["proposed", "settled"]),
                )
                .order_by(Recommendation.edge.desc())
                .all()
            ):
                key = (r.game_id, r.market, r.side, r.line)
                if key not in seen:
                    seen.add(key)
                    picks.append(r)

    if not picks:
        console.print("  No picks today.")
    else:
        from collections import Counter
        matchup_counts = Counter(
            f"{game_map[r.game_id].away_team}@{game_map[r.game_id].home_team}"
            for r in picks if r.game_id in game_map
        )
        for r in picks:
            g = game_map.get(r.game_id)
            if g:
                base = f"{g.away_team}@{g.home_team}"
                is_ufc = g.sport == "UFC"
                if not is_ufc and matchup_counts[base] > 1:
                    from datetime import timezone, timedelta
                    et = g.start_time_utc.replace(tzinfo=timezone.utc).astimezone(
                        timezone(timedelta(hours=-4))
                    )
                    matchup = f"{base} {et.strftime('%I%p').lstrip('0').lower()}"
                else:
                    matchup = base
                sport_tag = " [UFC]" if is_ufc else ""
            else:
                matchup = f"game#{r.game_id}"
                sport_tag = ""
            line_str = f" {r.line}" if r.line else ""
            price = f"+{r.price_american}" if r.price_american > 0 else str(r.price_american)
            console.print(
                f"  {matchup:<22}  {r.market}{line_str} {r.side:<6}  "
                f"{price:>6}  edge={r.edge:+.3f}  [{r.tier}]{sport_tag}"
            )


def main() -> None:
    app()


if __name__ == "__main__":
    main()

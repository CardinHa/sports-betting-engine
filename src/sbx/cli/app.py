from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Optional

import typer
from rich.console import Console

from sbx.core.config import get_settings
from sbx.core.logging import configure_logging
from sbx.data.db import migrate, session_scope
from sbx.data.schema import Recommendation, Game
from sbx.pipelines.ingest_mlb import ingest_mlb_day
from sbx.pipelines.recommend_mlb import recommend_mlb_day
from sbx.providers.base import register_default_providers
from sbx.reporting.formatter import format_day_summary, format_recommendation_json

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
) -> None:
    """Fetch MLB schedule + odds and store to database."""
    _setup()
    d = _parse_date(date_str)
    console.print(f"Ingesting MLB games for {d.isoformat()}...")
    result = ingest_mlb_day(d)
    console.print(f"[green]Done.[/] {result.games_stored} games, {result.odds_stored} odds stored.")
    if result.errors:
        for e in result.errors:
            console.print(f"[yellow]Warning:[/] {e}")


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
    if format_type == "json":
        for rd in rec_dicts:
            console.print(format_recommendation_json(rd))
    else:
        console.print(format_day_summary(rec_dicts))


def main() -> None:
    app()

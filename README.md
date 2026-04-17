# sbx — Sports Betting Engine

Local MLB-first betting research and recommendation engine. **Reports only — never places bets.**

Produces quantitative reports with reasoning, stats, confidence ratings, historical hit-rate context, and suggested stake sizing. Learns from actual results (Wave 2).

## Quickstart (offline, no keys)

```powershell
# Clone and bootstrap
.\scripts\bootstrap.ps1

# Run doctor to verify setup
sbx doctor

# Ingest today's MLB schedule + odds (mock data)
sbx ingest --date 2026-04-17

# Generate recommendations
sbx recommend --date 2026-04-17

# View report
sbx show --date 2026-04-17

# Full smoke test
.\scripts\smoke.ps1
```

## Architecture

```
CLI (Typer) → Pipelines → Features + Models → Edge/Risk → Reporting
                 ↓               ↓                ↓
              Providers     Confidence        Unit Ladder
                 ↓                              ↓
              Storage (SQLite)              History
```

## Reports include

- Model probability vs market probability
- Edge % and expected value (EV)
- Confidence score (0–100) with tier label
- Tier-based suggested units (0.5u–3.0u), Kelly-capped
- Historical hit-rate for the market/side
- Risk score and pass/propose gate reasoning

## Development

```powershell
.\.venv\Scripts\Activate.ps1
pytest tests/ -v                     # all tests
pytest tests/unit/ -v                # unit only
pytest tests/integration/ -v -m integration  # e2e
ruff check src/ tests/
mypy src/sbx/
```

## Design

See `docs/superpowers/specs/2026-04-16-sports-betting-engine-design.md`

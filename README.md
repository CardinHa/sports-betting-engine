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

## Daily automation (Windows Task Scheduler)

Two scheduled tasks keep data flowing without manual runs:

- **DailyMorning** (default 10:00 local) — `sbx results -d <yesterday>` then `sbx grade --from <yesterday> --to <yesterday>`
- **DailyAfternoon** (default 16:00 local) — `sbx ingest -d <today>` then `sbx recommend -d <today>`

Install (idempotent — re-running updates the times):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install_scheduled_tasks.ps1
# Custom times:
powershell -ExecutionPolicy Bypass -File scripts\install_scheduled_tasks.ps1 -MorningTime 09:30 -AfternoonTime 15:30
```

Logs land in `data\logs\daily_<date>_<morning|afternoon>.log`.

Inspect / trigger / remove:

```powershell
Get-ScheduledTask -TaskPath \SBX\
Start-ScheduledTask -TaskPath \SBX\ -TaskName DailyAfternoon  # run now
powershell -ExecutionPolicy Bypass -File scripts\uninstall_scheduled_tasks.ps1
```

Tasks run only when the user is logged on (no stored password). Times are local — set them so the morning run lands after MLB games are final and the afternoon run lands before first pitch.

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

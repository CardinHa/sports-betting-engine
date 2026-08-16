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
# Use today's date — `recommend` only evaluates games that haven't started yet,
# so a past date produces zero recommendations.
$today = Get-Date -Format yyyy-MM-dd
sbx ingest --date $today

# Generate recommendations
sbx recommend --date $today

# View report
sbx show --date $today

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

Five scheduled tasks keep data flowing without manual runs:

- **DailyMorning** (default 10:00 local) — `sbx results -d <yesterday>` for each sport, then `sbx grade --from <yesterday> --to <yesterday>`
- **DailyMidday** (default 12:00 local) — `sbx ingest` + `sbx recommend` to catch early-afternoon first pitches
- **DailyAfternoon** (default 16:00 local) — `sbx ingest -d <today>` then `sbx recommend -d <today>` (main pass, incl. other sports)
- **DailyEvening** (default 18:00 local) — re-ingest + re-recommend to capture late-posting MLB odds
- **DailyLateNight** (default 22:00 local) — final re-ingest + re-recommend for very late west-coast starts

Ingest and recommend are idempotent for ungraded data, so the overlapping passes are safe.

Install (idempotent — re-running updates the times):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install_scheduled_tasks.ps1
# Custom times:
powershell -ExecutionPolicy Bypass -File scripts\install_scheduled_tasks.ps1 `
    -MorningTime 09:30 -MiddayTime 11:30 -AfternoonTime 15:30 `
    -EveningTime 19:00 -LateNightTime 22:30
```

Logs land in `data\logs\daily_<date>_<morning|midday|afternoon|evening|latenight>.log`.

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
ruff check src/ tests/ scripts/         # enforced in CI
mypy src/sbx/                # strict mode configured; not currently clean, not enforced in CI
```

## Design

See `docs/design/2026-04-16-sports-betting-engine-design.md`

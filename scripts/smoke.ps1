$ErrorActionPreference = "Stop"
Write-Host "=== sbx smoke test ===" -ForegroundColor Cyan

# Activate venv
.\.venv\Scripts\Activate.ps1

# Run doctor
Write-Host "1/4 — doctor" -ForegroundColor Yellow
python -m sbx.cli.app doctor

# Ingest
Write-Host "2/4 — ingest" -ForegroundColor Yellow
python -m sbx.cli.app ingest --date 2026-04-17

# Recommend
Write-Host "3/4 — recommend" -ForegroundColor Yellow
python -m sbx.cli.app recommend --date 2026-04-17

# Show
Write-Host "4/4 — show" -ForegroundColor Yellow
python -m sbx.cli.app show --date 2026-04-17

Write-Host "=== smoke test PASSED ===" -ForegroundColor Green

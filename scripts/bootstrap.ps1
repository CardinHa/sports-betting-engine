$ErrorActionPreference = "Stop"
$py = Get-Command py -ErrorAction SilentlyContinue
if (-not $py) { Write-Error "Python launcher 'py' not found"; exit 1 }
py -3.12 -m venv .venv 2>$null
if (-not (Test-Path .venv)) { py -3.11 -m venv .venv }
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip wheel
pip install -e ".[dev,real]"
if (-not (Test-Path data)) { New-Item -ItemType Directory -Path data | Out-Null }
if (-not (Test-Path data/cache)) { New-Item -ItemType Directory -Path data/cache | Out-Null }
if (-not (Test-Path data/models)) { New-Item -ItemType Directory -Path data/models | Out-Null }
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
Write-Host "Bootstrap complete. Activate with .\.venv\Scripts\Activate.ps1"

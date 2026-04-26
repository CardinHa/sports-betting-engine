# Daily afternoon run: ingest today's slate + odds, then produce recommendations.
# Default schedule: 16:00 local (well before MLB first pitch).

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path $PSScriptRoot -Parent
Set-Location $RepoRoot

. (Join-Path $PSScriptRoot "_sbx_env.ps1")

$Python = Resolve-SbxPython -RepoRoot $RepoRoot

$LogDir = Join-Path $RepoRoot "data\logs"
if (-not (Test-Path $LogDir)) { New-Item -ItemType Directory -Path $LogDir | Out-Null }

$Today = Get-Date -Format "yyyy-MM-dd"
$LogFile = Join-Path $LogDir "daily_${Today}_afternoon.log"

Add-Content -Path $LogFile -Value "===== afternoon run ${Today} ====="
Add-Content -Path $LogFile -Value "python: $Python"

# Ingest MLB first so a failure here aborts before recommend.
$rc = Invoke-SbxLogged -Python $Python -Args @("ingest", "-d", $Today, "-s", "MLB") -LogFile $LogFile
if ($rc -ne 0) {
    Add-Content -Path $LogFile -Value "MLB ingest failed (exit $rc), skipping recommend"
    Add-Content -Path $LogFile -Value "===== afternoon run aborted ====="
    exit $rc
}

# Recommend uses MLB data — run before the slower multi-sport ingest.
$rc2 = Invoke-SbxLogged -Python $Python -Args @("recommend", "-d", $Today) -LogFile $LogFile

# Data-collection-only sports (no models yet). Failures are non-fatal — we want the
# main MLB pipeline to remain green even if NBA/UFC/Tennis providers hiccup.
foreach ($sport in @("NBA", "UFC", "Tennis")) {
    $sc = Invoke-SbxLogged -Python $Python -Args @("ingest", "-d", $Today, "-s", $sport) -LogFile $LogFile
    if ($sc -ne 0) {
        Add-Content -Path $LogFile -Value "$sport ingest failed (exit $sc) — continuing"
    }
}

Add-Content -Path $LogFile -Value "===== afternoon run done (mlb_ingest=$rc, recommend=$rc2) ====="
exit $rc2

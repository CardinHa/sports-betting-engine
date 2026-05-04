# Daily midday catch-up: ingest + recommend before early afternoon first pitches.
# Default schedule: 12:00 local. MLB regularly schedules 1:00–2:00 PM ET starts
# (especially Saturday/Sunday afternoon games), and odds typically finalize a
# few hours before — well before the 16:00 afternoon task fires.
#
# Both `ingest` and `recommend` are idempotent for ungraded data, so it is
# safe to run alongside the afternoon and evening passes.

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path $PSScriptRoot -Parent
Set-Location $RepoRoot

. (Join-Path $PSScriptRoot "_sbx_env.ps1")

$Python = Resolve-SbxPython -RepoRoot $RepoRoot

$LogDir = Join-Path $RepoRoot "data\logs"
if (-not (Test-Path $LogDir)) { New-Item -ItemType Directory -Path $LogDir | Out-Null }

$Today = Get-Date -Format "yyyy-MM-dd"
$LogFile = Join-Path $LogDir "daily_${Today}_midday.log"

Add-Content -Path $LogFile -Value "===== midday run ${Today} ====="
Add-Content -Path $LogFile -Value "python: $Python"

$rc = Invoke-SbxLogged -Python $Python -Args @("ingest", "-d", $Today, "-s", "MLB") -LogFile $LogFile
if ($rc -ne 0) {
    Add-Content -Path $LogFile -Value "MLB ingest failed (exit $rc), skipping recommend"
    Add-Content -Path $LogFile -Value "===== midday run aborted ====="
    exit $rc
}

$rc2 = Invoke-SbxLogged -Python $Python -Args @("recommend", "-d", $Today) -LogFile $LogFile

Add-Content -Path $LogFile -Value "===== midday run done (mlb_ingest=$rc, recommend=$rc2) ====="
exit $rc2

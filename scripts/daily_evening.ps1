# Daily evening catch-up: re-ingest + re-recommend so late-posting odds for
# west-coast / late-start games still produce picks before first pitch.
# Default schedule: 18:00 local. The afternoon task at 16:00 fires before
# many late games' odds have posted; this pass plugs the coverage gap.
#
# Both `ingest` and `recommend` are idempotent for ungraded data, so it is
# safe to run repeatedly. Multi-sport ingest is intentionally skipped here —
# the afternoon task already covers NBA / UFC / Tennis once a day.

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path $PSScriptRoot -Parent
Set-Location $RepoRoot

. (Join-Path $PSScriptRoot "_sbx_env.ps1")

$Python = Resolve-SbxPython -RepoRoot $RepoRoot

$LogDir = Join-Path $RepoRoot "data\logs"
if (-not (Test-Path $LogDir)) { New-Item -ItemType Directory -Path $LogDir | Out-Null }

$Today = Get-Date -Format "yyyy-MM-dd"
$LogFile = Join-Path $LogDir "daily_${Today}_evening.log"

Add-Content -Path $LogFile -Value "===== evening run ${Today} ====="
Add-Content -Path $LogFile -Value "python: $Python"

$rc = Invoke-SbxLogged -Python $Python -Args @("ingest", "-d", $Today, "-s", "MLB") -LogFile $LogFile
if ($rc -ne 0) {
    Add-Content -Path $LogFile -Value "MLB ingest failed (exit $rc), skipping recommend"
    Add-Content -Path $LogFile -Value "===== evening run aborted ====="
    exit $rc
}

$rc2 = Invoke-SbxLogged -Python $Python -Args @("recommend", "-d", $Today) -LogFile $LogFile

Add-Content -Path $LogFile -Value "===== evening run done (mlb_ingest=$rc, recommend=$rc2) ====="
exit $rc2

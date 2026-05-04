# Daily late-night catch-up: re-ingest + re-recommend after the evening pass
# so that very late west-coast starts (10:00 PM+ ET first pitch) are still
# captured. Default schedule: 22:00 local.
#
# Both `ingest` and `recommend` are idempotent for ungraded data, so it is
# safe to run alongside the earlier passes.

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path $PSScriptRoot -Parent
Set-Location $RepoRoot

. (Join-Path $PSScriptRoot "_sbx_env.ps1")

$Python = Resolve-SbxPython -RepoRoot $RepoRoot

$LogDir = Join-Path $RepoRoot "data\logs"
if (-not (Test-Path $LogDir)) { New-Item -ItemType Directory -Path $LogDir | Out-Null }

$Today = Get-Date -Format "yyyy-MM-dd"
$LogFile = Join-Path $LogDir "daily_${Today}_latenight.log"

Add-Content -Path $LogFile -Value "===== latenight run ${Today} ====="
Add-Content -Path $LogFile -Value "python: $Python"

$rc = Invoke-SbxLogged -Python $Python -Args @("ingest", "-d", $Today, "-s", "MLB") -LogFile $LogFile
if ($rc -ne 0) {
    Add-Content -Path $LogFile -Value "MLB ingest failed (exit $rc), skipping recommend"
    Add-Content -Path $LogFile -Value "===== latenight run aborted ====="
    exit $rc
}

$rc2 = Invoke-SbxLogged -Python $Python -Args @("recommend", "-d", $Today) -LogFile $LogFile

Add-Content -Path $LogFile -Value "===== latenight run done (mlb_ingest=$rc, recommend=$rc2) ====="
exit $rc2

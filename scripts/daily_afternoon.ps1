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

$rc = Invoke-SbxLogged -Python $Python -Args @("ingest", "-d", $Today) -LogFile $LogFile
if ($rc -ne 0) {
    Add-Content -Path $LogFile -Value "ingest failed (exit $rc), skipping recommend"
    Add-Content -Path $LogFile -Value "===== afternoon run aborted ====="
    exit $rc
}

$rc2 = Invoke-SbxLogged -Python $Python -Args @("recommend", "-d", $Today) -LogFile $LogFile

Add-Content -Path $LogFile -Value "===== afternoon run done (ingest=$rc, recommend=$rc2) ====="
exit $rc2

# Daily morning run: ingest yesterday's results, then grade.
# Default schedule: 10:00 local (after most MLB games are final).

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path $PSScriptRoot -Parent
Set-Location $RepoRoot

. (Join-Path $PSScriptRoot "_sbx_env.ps1")

$Python = Resolve-SbxPython -RepoRoot $RepoRoot

$LogDir = Join-Path $RepoRoot "data\logs"
if (-not (Test-Path $LogDir)) { New-Item -ItemType Directory -Path $LogDir | Out-Null }

$Today = Get-Date -Format "yyyy-MM-dd"
$Yesterday = (Get-Date).AddDays(-1).ToString("yyyy-MM-dd")
$LogFile = Join-Path $LogDir "daily_${Today}_morning.log"

Add-Content -Path $LogFile -Value "===== morning run ${Today} (grading ${Yesterday}) ====="
Add-Content -Path $LogFile -Value "python: $Python"

$rc = Invoke-SbxLogged -Python $Python -Args @("results", "-d", $Yesterday) -LogFile $LogFile
if ($rc -ne 0) {
    Add-Content -Path $LogFile -Value "results failed (exit $rc), continuing to grade anyway"
}

$rc2 = Invoke-SbxLogged -Python $Python -Args @("grade", "--from", $Yesterday, "--to", $Yesterday) -LogFile $LogFile

Add-Content -Path $LogFile -Value "===== morning run done (results=$rc, grade=$rc2) ====="
exit ([Math]::Max($rc, $rc2))

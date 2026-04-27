# Daily morning run: ingest yesterday's results across all sports, then grade.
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

# MLB: drives grading. A failure here is fatal.
$rc = Invoke-SbxLogged -Python $Python -Args @("results", "-d", $Yesterday, "-s", "MLB") -LogFile $LogFile
if ($rc -ne 0) {
    Add-Content -Path $LogFile -Value "MLB results failed (exit $rc), continuing to grade anyway"
}

# NBA / UFC / Tennis: capture outcome labels alongside odds history. Failures
# here are non-fatal — the morning task should not break if a sport's API
# hiccups. Each call also picks up the prior 2 days via OddsAPI's daysFrom=3
# window, so a one-day outage doesn't lose data.
foreach ($sport in @("NBA", "UFC", "Tennis")) {
    $sc = Invoke-SbxLogged -Python $Python -Args @("results", "-d", $Yesterday, "-s", $sport) -LogFile $LogFile
    if ($sc -ne 0) {
        Add-Content -Path $LogFile -Value "$sport results failed (exit $sc) — continuing"
    }
}

$rc2 = Invoke-SbxLogged -Python $Python -Args @("grade", "--from", $Yesterday, "--to", $Yesterday) -LogFile $LogFile

Add-Content -Path $LogFile -Value "===== morning run done (mlb_results=$rc, grade=$rc2) ====="
exit ([Math]::Max($rc, $rc2))

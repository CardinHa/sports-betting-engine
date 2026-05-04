# Register five Windows scheduled tasks for daily MLB ingest/grade automation.
# Defaults: morning 10:00 (grade), midday 12:00, afternoon 16:00,
# evening 18:00, latenight 22:00 (all local time, assumes ET).
# Override with -MorningTime / -MiddayTime / -AfternoonTime /
# -EveningTime / -LateNightTime (24h "HH:mm").
#
# Coverage rationale: MLB game first pitches span roughly 13:00–22:30 ET on a
# typical day. OddsAPI only returns markets for upcoming/live games, so a
# single-pass ingest will miss any game whose odds either haven't yet posted
# or have already cleared the cache. Five passes cover:
#   morning   (10:00) — grade yesterday's results, ingest cross-sport schedule
#   midday    (12:00) — odds for early afternoon games (1–3 PM ET first pitch)
#   afternoon (16:00) — main slate odds (7 PM ET first pitches)
#   evening   (18:00) — re-ingest catches late-posting odds for west-coast 8 PM games
#   latenight (22:00) — picks up super-late 10 PM+ ET first pitches
# All ingest+recommend operations are idempotent for ungraded data.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\install_scheduled_tasks.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\install_scheduled_tasks.ps1 `
#       -MorningTime 09:30 -MiddayTime 11:30 -AfternoonTime 15:30 `
#       -EveningTime 19:00 -LateNightTime 22:30

[CmdletBinding()]
param(
    [string]$MorningTime = "10:00",
    [string]$MiddayTime = "12:00",
    [string]$AfternoonTime = "16:00",
    [string]$EveningTime = "18:00",
    [string]$LateNightTime = "22:00",
    [string]$TaskFolder = "SBX"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path $PSScriptRoot -Parent

function Register-SbxTask {
    param(
        [string]$Name,
        [string]$ScriptPath,
        [string]$AtTime,
        [string]$Description
    )
    $taskPath = "\$TaskFolder\"
    $action = New-ScheduledTaskAction `
        -Execute "powershell.exe" `
        -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$ScriptPath`"" `
        -WorkingDirectory $RepoRoot
    $trigger = New-ScheduledTaskTrigger -Daily -At $AtTime
    $settings = New-ScheduledTaskSettingsSet `
        -StartWhenAvailable `
        -DontStopOnIdleEnd `
        -AllowStartIfOnBatteries `
        -DontStopIfGoingOnBatteries `
        -ExecutionTimeLimit (New-TimeSpan -Minutes 30)
    $principal = New-ScheduledTaskPrincipal `
        -UserId "$env:USERDOMAIN\$env:USERNAME" `
        -LogonType Interactive `
        -RunLevel Limited

    $existing = Get-ScheduledTask -TaskPath $taskPath -TaskName $Name -ErrorAction SilentlyContinue
    if ($existing) {
        Write-Host "Updating existing task: $taskPath$Name"
        Unregister-ScheduledTask -TaskPath $taskPath -TaskName $Name -Confirm:$false
    } else {
        Write-Host "Creating task: $taskPath$Name"
    }
    Register-ScheduledTask `
        -TaskName $Name `
        -TaskPath $taskPath `
        -Action $action `
        -Trigger $trigger `
        -Settings $settings `
        -Principal $principal `
        -Description $Description | Out-Null
}

$morningScript = Join-Path $RepoRoot "scripts\daily_morning.ps1"
$middayScript = Join-Path $RepoRoot "scripts\daily_midday.ps1"
$afternoonScript = Join-Path $RepoRoot "scripts\daily_afternoon.ps1"
$eveningScript = Join-Path $RepoRoot "scripts\daily_evening.ps1"
$lateNightScript = Join-Path $RepoRoot "scripts\daily_latenight.ps1"

if (-not (Test-Path $morningScript)) { throw "missing $morningScript" }
if (-not (Test-Path $middayScript)) { throw "missing $middayScript" }
if (-not (Test-Path $afternoonScript)) { throw "missing $afternoonScript" }
if (-not (Test-Path $eveningScript)) { throw "missing $eveningScript" }
if (-not (Test-Path $lateNightScript)) { throw "missing $lateNightScript" }

Register-SbxTask `
    -Name "DailyMorning" `
    -ScriptPath $morningScript `
    -AtTime $MorningTime `
    -Description "SBX: ingest yesterday's results across sports and grade open recs/parlays."

Register-SbxTask `
    -Name "DailyMidday" `
    -ScriptPath $middayScript `
    -AtTime $MiddayTime `
    -Description "SBX: ingest today's MLB odds + recommend to catch early-afternoon first-pitch games."

Register-SbxTask `
    -Name "DailyAfternoon" `
    -ScriptPath $afternoonScript `
    -AtTime $AfternoonTime `
    -Description "SBX: ingest today's MLB schedule + odds and produce recommendations."

Register-SbxTask `
    -Name "DailyEvening" `
    -ScriptPath $eveningScript `
    -AtTime $EveningTime `
    -Description "SBX: re-ingest + re-recommend to capture late-posting MLB odds."

Register-SbxTask `
    -Name "DailyLateNight" `
    -ScriptPath $lateNightScript `
    -AtTime $LateNightTime `
    -Description "SBX: final re-ingest + re-recommend to catch super-late west-coast games."

Write-Host ""
Write-Host "Installed. Logs will appear under data\logs\daily_<date>_<morning|midday|afternoon|evening|latenight>.log"
Write-Host "Inspect with: Get-ScheduledTask -TaskPath \$TaskFolder\"
Write-Host "Run now (test): Start-ScheduledTask -TaskPath \$TaskFolder\ -TaskName DailyLateNight"

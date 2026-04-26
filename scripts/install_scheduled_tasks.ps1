# Register two Windows scheduled tasks for daily MLB ingest/grade automation.
# Defaults: morning 10:00, afternoon 16:00 (local time, assumes ET).
# Override with -MorningTime / -AfternoonTime (24h "HH:mm").
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\install_scheduled_tasks.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\install_scheduled_tasks.ps1 -MorningTime 09:30 -AfternoonTime 15:30

[CmdletBinding()]
param(
    [string]$MorningTime = "10:00",
    [string]$AfternoonTime = "16:00",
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
$afternoonScript = Join-Path $RepoRoot "scripts\daily_afternoon.ps1"

if (-not (Test-Path $morningScript)) { throw "missing $morningScript" }
if (-not (Test-Path $afternoonScript)) { throw "missing $afternoonScript" }

Register-SbxTask `
    -Name "DailyMorning" `
    -ScriptPath $morningScript `
    -AtTime $MorningTime `
    -Description "SBX: ingest yesterday's MLB results and grade open recs/parlays."

Register-SbxTask `
    -Name "DailyAfternoon" `
    -ScriptPath $afternoonScript `
    -AtTime $AfternoonTime `
    -Description "SBX: ingest today's MLB schedule + odds and produce recommendations."

Write-Host ""
Write-Host "Installed. Logs will appear under data\logs\daily_<date>_<morning|afternoon>.log"
Write-Host "Inspect with: Get-ScheduledTask -TaskPath \$TaskFolder\"
Write-Host "Run now (test): Start-ScheduledTask -TaskPath \$TaskFolder\ -TaskName DailyAfternoon"

# Remove SBX daily scheduled tasks.

[CmdletBinding()]
param([string]$TaskFolder = "SBX")

$ErrorActionPreference = "Stop"
$taskPath = "\$TaskFolder\"

foreach ($name in @("DailyMorning", "DailyAfternoon", "DailyEvening")) {
    $existing = Get-ScheduledTask -TaskPath $taskPath -TaskName $name -ErrorAction SilentlyContinue
    if ($existing) {
        Write-Host "Removing $taskPath$name"
        Unregister-ScheduledTask -TaskPath $taskPath -TaskName $name -Confirm:$false
    } else {
        Write-Host "Not registered: $taskPath$name"
    }
}

Write-Host "Done. Logs under data\logs\ are kept; delete manually if desired."

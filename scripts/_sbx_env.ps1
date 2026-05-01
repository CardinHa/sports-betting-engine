# Dot-source from other scripts to set $Script:SbxPython and PYTHONPATH.
# Tries .venv first; falls back to uv-managed Python (AppLocker-safe path).

function Resolve-SbxPython {
    [CmdletBinding()]
    param([Parameter(Mandatory=$true)][string]$RepoRoot)

    $venvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    if (Test-Path $venvPy) {
        try {
            & $venvPy -c "import sbx" 2>$null
            if ($LASTEXITCODE -eq 0) {
                $env:PYTHONPATH = ""
                return $venvPy
            }
        } catch { }
    }

    $uvRoot = Join-Path $env:APPDATA "uv\python"
    if (Test-Path $uvRoot) {
        $candidate = Get-ChildItem $uvRoot -Directory |
            Where-Object { $_.Name -match "^cpython-3\.(11|12|13|14)\." } |
            Sort-Object Name -Descending |
            Select-Object -First 1
        if ($candidate) {
            $uvPy = Join-Path $candidate.FullName "python.exe"
            if (Test-Path $uvPy) {
                $sitePackages = Join-Path $RepoRoot ".venv\Lib\site-packages"
                $srcPath = Join-Path $RepoRoot "src"
                $env:PYTHONPATH = "$srcPath;$sitePackages"
                return $uvPy
            }
        }
    }

    throw "Could not locate a working Python interpreter (tried .venv and uv-managed)."
}

function Invoke-SbxLogged {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory=$true)][string]$Python,
        [Parameter(Mandatory=$true)][string[]]$Args,
        [Parameter(Mandatory=$true)][string]$LogFile
    )
    $stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $cmd = "sbx " + ($Args -join " ")
    Add-Content -Path $LogFile -Value "[$stamp] >>> $cmd"
    & $Python -m sbx.cli.app @Args 2>&1 | Tee-Object -FilePath $LogFile -Append | Out-Null
    $code = $LASTEXITCODE
    $stamp2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Add-Content -Path $LogFile -Value "[$stamp2] <<< exit $code"
    return $code
}

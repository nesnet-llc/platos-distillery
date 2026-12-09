$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $root) { $root = (Get-Location).Path }
Set-Location $root

$pyCandidates = @(
    (Join-Path $root ".venv\Scripts\python.exe"),
    (Join-Path (Split-Path -Parent $root) ".venv\Scripts\python.exe")
)
$py = $pyCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $py) {
    throw "venv python not found. Looked in:`n$($pyCandidates -join "`n")`nRun setup.ps1 first."
}

$results = Join-Path $root "library\results"
New-Item -ItemType Directory -Force -Path $results | Out-Null

$port = 8765
$url = "http://127.0.0.1:$port/"
# Only the dashboard starts by default. -StartRun also launches a run
# with the script defaults; runs otherwise start from New run.
$serverOnly = -not ($args -contains "-StartRun")

$existing = @(Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue)
$serveHere = $existing.Count -eq 0
if (-not $serveHere) {
    $occupant = $existing[0].OwningProcess
    Write-Host "Dashboard server already listening on $url (PID $occupant)"
    Write-Host "Stop that process, then run this script again to see its output here:"
    Write-Host "  Stop-Process -Id $occupant"
}

if (-not $serverOnly) {
    $runOut = Join-Path $results "viz_run.log"
    $runErr = Join-Path $results "viz_run.err"
    $run = Start-Process -FilePath $py `
        -ArgumentList @("-u", (Join-Path $root "distill.py")) `
        -WorkingDirectory $root `
        -RedirectStandardOutput $runOut `
        -RedirectStandardError $runErr `
        -WindowStyle Hidden `
        -PassThru
    Write-Host "Started run PID $($run.Id)  (logs: $runOut)"
}

if (-not $serveHere) {
    Start-Process $url
    Write-Host "Open $url  (localhost only, on this machine)"
    return
}

# The server blocks this window. Open the browser once it has had time to bind.
Start-Process -FilePath "powershell.exe" -WindowStyle Hidden -ArgumentList @(
    "-NoProfile", "-Command", "Start-Sleep -Milliseconds 400; Start-Process '$url'"
)
Write-Host "Dashboard server on $url  (localhost only). Ctrl+C to stop."
& $py (Join-Path $root "viz_server.py") --host 127.0.0.1 --port "$port"

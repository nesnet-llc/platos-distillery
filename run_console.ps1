# Shows a run's console output in its own window.
#
# viz_server.py opens this when a run starts from the dashboard. It follows the
# run's log files (stdout, and stderr in yellow), so the run itself keeps writing
# to those files and the Stop button and auto-restart work as before. Closing
# this window does not stop the run. When a new run starts, the files are
# emptied and this window carries on with the new run.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File run_console.ps1 `
#       -Log library\results\viz_run.log -Err library\results\viz_run.err
param(
    [Parameter(Mandatory = $true)][string]$Log,
    [string]$Err = "",
    # Bytes of earlier output to show when the window opens mid-run.
    [int]$TailBytes = 65536
)

try { $Host.UI.RawUI.WindowTitle = "Plato run output" } catch {}
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch {}

function New-Follower([string]$Path, [string]$Color) {
    return @{
        Path = $Path
        Color = $Color
        Stream = $null
        Decoder = (New-Object System.Text.UTF8Encoding($false)).GetDecoder()
        Pos = 0L
        SkipPartial = $false
    }
}

function Open-Follower($f) {
    if ($f.Stream) { return $true }
    if (-not (Test-Path -LiteralPath $f.Path)) { return $false }
    $share = [System.IO.FileShare]::ReadWrite -bor [System.IO.FileShare]::Delete
    try {
        # Buffer size 1 turns off FileStream's own buffer, so every read sees
        # what the run has written since.
        $f.Stream = New-Object System.IO.FileStream($f.Path, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, $share, 1)
    } catch {
        return $false
    }
    $len = $f.Stream.Length
    if ($len -gt $TailBytes) {
        $f.Pos = $len - $TailBytes
        $f.SkipPartial = $true
    }
    return $true
}

function Show-New($f) {
    if (-not (Open-Follower $f)) { return $false }
    try {
        $len = $f.Stream.Length
    } catch {
        $f.Stream = $null
        return $false
    }
    if ($len -lt $f.Pos) {
        # The server emptied the file for a new run.
        $f.Pos = 0L
        $f.SkipPartial = $false
        $f.Decoder.Reset()
        if ($f.Color -eq "") {
            Write-Host ""
            Write-Host "---- new run ----" -ForegroundColor DarkGray
        }
    }
    if ($len -eq $f.Pos) { return $false }
    $count = [int][Math]::Min([long]($len - $f.Pos), [long]1048576)
    $buf = New-Object byte[] $count
    $f.Stream.Position = $f.Pos
    $n = $f.Stream.Read($buf, 0, $count)
    if ($n -le 0) { return $false }
    $f.Pos += $n
    $chars = New-Object char[] ($f.Decoder.GetCharCount($buf, 0, $n))
    $m = $f.Decoder.GetChars($buf, 0, $n, $chars, 0)
    $text = [string]::new($chars, 0, $m)
    if ($f.SkipPartial) {
        $cut = $text.IndexOf("`n")
        if ($cut -lt 0) { return $true }
        $text = $text.Substring($cut + 1)
        $f.SkipPartial = $false
    }
    if ($text.Length -eq 0) { return $true }
    if ($f.Color -eq "") {
        [Console]::Write($text)
    } else {
        Write-Host $text -NoNewline -ForegroundColor $f.Color
    }
    return $true
}

$followers = @(New-Follower $Log "")
if ($Err) { $followers += New-Follower $Err "Yellow" }

Write-Host "Following $Log" -ForegroundColor DarkGray
Write-Host "Closing this window does not stop the run. Use Stop run in the dashboard." -ForegroundColor DarkGray
Write-Host ""

while ($true) {
    $any = $false
    foreach ($f in $followers) {
        if (Show-New $f) { $any = $true }
    }
    if (-not $any) { Start-Sleep -Milliseconds 250 }
}

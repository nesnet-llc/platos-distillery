$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "Creating venv at $PSScriptRoot\.venv"
if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
    & python -m venv .venv
}

$py = ".\.venv\Scripts\python.exe"
Write-Host "Upgrading pip..."
& $py -m pip install --upgrade pip

$torchIndexes = @(
    "https://download.pytorch.org/whl/cu132",
    "https://download.pytorch.org/whl/cu130",
    "https://download.pytorch.org/whl/cu126"
)

$torchOk = $false
foreach ($idx in $torchIndexes) {
    Write-Host "Trying torch from $idx ..."
    & $py -m pip install torch --index-url $idx
    if ($LASTEXITCODE -eq 0) {
        $torchOk = $true
        Write-Host "Installed torch from $idx"
        break
    }
    Write-Host "Torch install from $idx failed (exit $LASTEXITCODE); trying next."
}

if (-not $torchOk) {
    throw "Failed to install a CUDA build of torch from cu132/cu130/cu126."
}

Write-Host "Installing remaining requirements..."
& $py -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "pip install -r requirements.txt failed" }

Write-Host "Verifying torch CUDA..."
& $py -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA')"
if ($LASTEXITCODE -ne 0) { throw "torch import failed" }

Write-Host "Setup complete."

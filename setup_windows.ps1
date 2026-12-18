# Creates .venv and installs everything needed to run the project on Windows.
# Run: powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
# Optional: -Python C:\path\to\python.exe to use a specific Python 3.11.
param([string]$Python)

Set-Location $PSScriptRoot
$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

function Stop-Setup($Message) {
    Write-Host "ERROR: $Message" -ForegroundColor Red
    exit 1
}

if (-not (Test-Path $venvPython)) {
    if ($Python) {
        $exe = $Python
        $pre = @()
    } else {
        $exe = "py"
        $pre = @("-3.11")
    }
    $version = $null
    try { $version = & $exe @pre -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null } catch {}
    if ($version -ne "3.11") {
        Stop-Setup "Python 3.11 was not found. Install it with 'winget install Python.Python.3.11', open a new terminal and run this again."
    }
    Write-Host "Creating .venv..."
    & $exe @pre -m venv .venv
    if ($LASTEXITCODE -ne 0) { Stop-Setup "Could not create .venv." }
}

Write-Host "Installing packages (this can take several minutes)..."
& $venvPython -m pip install --disable-pip-version-check -r requirements-windows.txt
if ($LASTEXITCODE -ne 0) { Stop-Setup "Package installation failed. See the messages above." }

& $venvPython -c "import cv2, gdown, gradio, imageio_ffmpeg, mediapipe, pytorch_lightning, sentencepiece, skimage, torch, torchaudio, torchvision; mediapipe.solutions.face_detection"
if ($LASTEXITCODE -ne 0) { Stop-Setup "The packages were installed but do not load. See the messages above." }

Write-Host "Setup finished." -ForegroundColor Green
if (-not (Test-Path "weights\vsr_trlrs2lrs3vox2avsp_base.pth")) {
    Write-Host "Next, download the model weights (955 MB):"
    Write-Host "  .\.venv\Scripts\python.exe download_weights.py"
}

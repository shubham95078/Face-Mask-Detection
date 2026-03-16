Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Write-Step($msg) {
  Write-Host ""
  Write-Host "==> $msg"
}

function Have-Command([string]$name) {
  return $null -ne (Get-Command $name -ErrorAction SilentlyContinue)
}

function Ensure-Python311 {
  Write-Step "Checking Python 3.11 (64-bit)"

  if (-not (Have-Command "py")) {
    throw "Python Launcher (py) not found. Install Python 3.11 (64-bit) from python.org and make sure the launcher is installed."
  }

  & py -3.11 -c "import sys,platform; assert sys.version_info[:2]==(3,11), sys.version; assert platform.architecture()[0]=='64bit', platform.architecture(); print(sys.version); print(platform.architecture())" | Out-Host
  if ($LASTEXITCODE -eq 0) { return }

  Write-Host "Python 3.11 was not found via the Python launcher." -ForegroundColor Yellow

  if (Have-Command "winget") {
    Write-Step "Installing Python 3.11 via winget"
    & winget install -e --id Python.Python.3.11 --silent --accept-package-agreements --accept-source-agreements | Out-Host

    Write-Step "Re-checking Python 3.11"
    & py -3.11 -c "import sys,platform; assert sys.version_info[:2]==(3,11), sys.version; assert platform.architecture()[0]=='64bit', platform.architecture(); print(sys.version); print(platform.architecture())" | Out-Host
    if ($LASTEXITCODE -eq 0) { return }
  }

  throw "Python 3.11 (64-bit) is required but not installed. Install it from python.org, then re-run this script."
}

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

Ensure-Python311

Write-Step "Creating virtual environment (.venv)"
if (-Not (Test-Path ".venv")) {
  & py -3.11 -m venv .venv
}

Write-Step "Upgrading pip"
& .\.venv\Scripts\python.exe -m pip install --upgrade pip

Write-Step "Installing dependencies"
& .\.venv\Scripts\python.exe -m pip install -r .\requirements-py311.txt

Write-Step "Done"
Write-Host "Next:"
Write-Host "  1) Put images in .\dataset\with_mask\ and .\dataset\without_mask\"
Write-Host "  2) Train: .\run_train.bat"
Write-Host "  3) Run browser app: .\run_browser_app.bat"


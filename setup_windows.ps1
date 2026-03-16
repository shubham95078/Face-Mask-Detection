Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$inner = Join-Path $here "Face-Mask-Detection-main\setup_windows.ps1"

if (-Not (Test-Path $inner)) {
  throw "Expected setup script not found at: $inner"
}

& powershell -ExecutionPolicy Bypass -File $inner


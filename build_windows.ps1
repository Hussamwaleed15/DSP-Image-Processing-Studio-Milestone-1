$ErrorActionPreference = "Stop"

$Python = if (Test-Path ".\.venv\Scripts\python.exe") {
  ".\.venv\Scripts\python.exe"
} else {
  "python"
}

& $Python -m PyInstaller `
  --noconfirm `
  --clean `
  --onefile `
  --console `
  --name DSP-Image-Processing-Studio-Milestone-1 `
  main.py
if ($LASTEXITCODE -ne 0) {
  throw "PyInstaller failed with exit code $LASTEXITCODE"
}

& ".\dist\DSP-Image-Processing-Studio-Milestone-1.exe" --self-test
if ($LASTEXITCODE -ne 0) {
  throw "Executable self-test failed with exit code $LASTEXITCODE"
}

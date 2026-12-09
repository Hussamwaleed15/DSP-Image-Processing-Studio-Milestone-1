$ErrorActionPreference = "Stop"

python -m PyInstaller `
  --noconfirm `
  --clean `
  --onefile `
  --console `
  --name DSP-Image-Processing-Studio-Milestone-1 `
  main.py

& ".\dist\DSP-Image-Processing-Studio-Milestone-1.exe" --self-test
if ($LASTEXITCODE -ne 0) {
  throw "Executable self-test failed with exit code $LASTEXITCODE"
}

# Standalone Windows acceptance test

Use a fresh 64-bit Windows VM, Windows Sandbox, or a fresh physical Windows
installation with no Python or project packages installed. Copy only the
executable and sample folder. Record the Windows edition and build with
`winver`. Check Installed Apps for Python and run
`Get-Command python,py -All -ErrorAction SilentlyContinue` in PowerShell.
Windows Store execution aliases do not constitute a Python installation.

From the copied files' directory, run:

```powershell
$exe = (Resolve-Path .\DSP-Image-Processing-Studio-Milestone-1.exe).Path
Get-FileHash -Algorithm SHA256 $exe
$p = Start-Process $exe -ArgumentList '--self-test' -Wait -PassThru -RedirectStandardOutput self-test.txt -RedirectStandardError self-test-errors.txt
$p.ExitCode
Get-Content self-test.txt,self-test-errors.txt
Start-Process $exe
```

Require exit code 0 and 23 passing checks. Open the included RGB and grayscale
PNGs. Save a JPEG and a BMP and reopen each. Follow the seven demo scenes.
Confirm the original remains visible, the changes appear in the processed
pane, histogram and spectrum plots render, and the combined result saves and
reopens. Record the hash, self-test output and screenshots from that machine.

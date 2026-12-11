$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$taskPython = Get-Command py -ErrorAction SilentlyContinue
if ($taskPython) {
    & py -3.12 -m venv .venv
} else {
    & python -m venv .venv
}
if ($LASTEXITCODE -ne 0) { throw 'Please install Python 3.12 x64 from https://www.python.org/downloads/windows/' }
& '.\.venv\Scripts\python.exe' -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed; check your network connection.' }
Write-Host 'Ready. Double-click start.bat to launch SoundDeck.'

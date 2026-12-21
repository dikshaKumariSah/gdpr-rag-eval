# Demo script: asks three questions, pausing before each one.
# Run from the project root:  .\demo.ps1
# Needs GEMINI_API_KEY set in this PowerShell window (it is never printed here).

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Host "Could not find $python. Create the virtual environment first (see README)." -ForegroundColor Red
    exit 1
}
if ([string]::IsNullOrEmpty($env:GEMINI_API_KEY)) {
    Write-Host 'GEMINI_API_KEY is not set. Run: $env:GEMINI_API_KEY = "your-key"' -ForegroundColor Red
    exit 1
}

$questions = @(
    "Within what time must a personal data breach be reported to the authority?",
    "What is the capital of France?",
    "What must a business based outside the EU do in writing if it offers goods to people inside the EU?"
)

Clear-Host

$n = 0
foreach ($q in $questions) {
    $n++
    Write-Host ""
    Write-Host "=== Question $n of $($questions.Count) ===" -ForegroundColor Cyan
    Write-Host $q -ForegroundColor Yellow
    Write-Host ""
    Read-Host "Press Enter to ask" | Out-Null
    Write-Host ""
    & $python -m src.answer $q
    Write-Host ""
}

Write-Host "Done." -ForegroundColor Green

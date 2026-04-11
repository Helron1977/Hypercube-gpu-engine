# Hypercube V7 - Cleanup Utility
$targetDir = Join-Path $PSScriptRoot "..\debug"

if (Test-Path $targetDir) {
    Write-Host "Cleaning directory: $targetDir..." -ForegroundColor Cyan
    Get-ChildItem -Path $targetDir -File | Remove-Item -Force
    Write-Host "Cleanup complete." -ForegroundColor Green
} else {
    Write-Warning "Directory $targetDir not found."
}

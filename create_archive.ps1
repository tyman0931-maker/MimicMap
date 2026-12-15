$ErrorActionPreference = "Stop"

$src = $PSScriptRoot
$tmp = Join-Path $env:TEMP "MimicMap"
$zip = Join-Path ([Environment]::GetFolderPath("Desktop")) "MimicMap.zip"

Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
Remove-Item -LiteralPath $zip -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Path $tmp | Out-Null

robocopy "$src\mimicmap" "$tmp\mimicmap" /E `
    /XD .venv .venv39 __pycache__ .pytest_cache build dist `
    /XF *.pyc *.pyo *.log

if ($LASTEXITCODE -gt 7) {
    throw "Failed to copy sources: robocopy exit $LASTEXITCODE"
}

Copy-Item -LiteralPath "$src\.gitignore" -Destination $tmp
Copy-Item -LiteralPath "$src\setup_openseeface.ps1" -Destination $tmp

New-Item -ItemType Directory -Path "$tmp\pc-tracker" | Out-Null
Copy-Item -LiteralPath "$src\pc-tracker\models.joblib" `
    -Destination "$tmp\pc-tracker\models.joblib"

$sizeBytes = (
    Get-ChildItem -LiteralPath $tmp -Recurse -File |
    Measure-Object -Property Length -Sum
).Sum

"{0:N1} МБ" -f ($sizeBytes / 1MB)

Compress-Archive -LiteralPath $tmp `
    -DestinationPath $zip `
    -Force

"Архив создан: $zip"

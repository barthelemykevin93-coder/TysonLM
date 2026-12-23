$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$python=Join-Path $PSScriptRoot '..\.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $python)) {throw 'Python TysonLM absent'}
& $python -X utf8 -B -m tysontrainer @args
exit $LASTEXITCODE

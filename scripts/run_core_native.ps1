# The core profile's 140 native-Windows runs (llama.cpp, Transformers, ExLlamaV3), in the
# profile's shuffled order. Resumable: re-running skips runs that already have a record.
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONUTF8 = "1"
$env:PATH = (Join-Path $PWD "tools\llama.cpp\b11706\bin") + ";" + $env:PATH
# runner + llama.cpp/Transformers workers in .venv-hf; ExLlamaV3 workers in their own venv
$env:QUANTBENCH_PYTHON_EXLLAMAV3 = (Join-Path $PWD ".venv-exl3\Scripts\python.exe")
.venv-hf\Scripts\quantbench.exe run --plan results\plans\core-native.json 2>&1 |
    ForEach-Object { "$_" } | Out-File -Encoding utf8 -Append logs\core-native.log
"exit=$LASTEXITCODE $(Get-Date -Format s)" | Out-File -Encoding utf8 -Append logs\core-native.log

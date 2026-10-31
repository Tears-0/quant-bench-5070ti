# Sequential GPU preparation for the `core` profile: one GPU job at a time.
# Each step is skipped when its output already exists, so the queue is resumable.
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONUTF8 = "1"
# the pinned llama.cpp build (docs/install/), not whatever is on the user's PATH
$env:PATH = (Join-Path $PWD "tools\llama.cpp\b11706\bin") + ";" + $env:PATH
$calib = "calib\c4-en-validation-00000.txt"
$status = "logs\gpu-queue-core-prep.status"

function Step($name, $done, $exe, [string[]]$argv) {
    if ($done -and (Test-Path $done)) { Add-Content $status "skip  $name"; return }
    Add-Content $status ("start {0} {1:s}" -f $name, (Get-Date))
    & $exe @argv 2>&1 | ForEach-Object { "$_" } | Out-File -Encoding utf8 "logs\$name.log"
    Add-Content $status ("end   {0} rc={1} {2:s}" -f $name, $LASTEXITCODE, (Get-Date))
}

$core = ".venv\Scripts\quantbench.exe"
$hf = ".venv-hf\Scripts\quantbench.exe"
$exl3 = ".venv-exl3\Scripts\quantbench.exe"

foreach ($m in "qwen3-4b", "qwen3-8b", "qwen3-14b") {
    Step "quantize-$m-imat" "models\$m\$m-iq4_xs.gguf" $core @("quantize", "--model", $m, "--formats", "gguf:Q4_K_M-imat,gguf:IQ4_XS", "--calibration", $calib)
}
foreach ($m in "qwen3-8b", "qwen3-14b") {
    Step "reference-$m-llamacpp" $null $core @("reference", "build", "--model", $m, "--engine", "llama.cpp")
}
foreach ($m in "qwen3-8b", "qwen3-14b") {
    Step "reference-$m-transformers" $null $hf @("reference", "build", "--model", $m, "--engine", "transformers")
}
foreach ($job in @(("qwen3-4b", "3.0"), ("qwen3-4b", "5.0"), ("qwen3-4b", "6.0"), ("qwen3-8b", "4.0"), ("qwen3-8b", "5.0"), ("qwen3-14b", "4.0"))) {
    $m, $b = $job
    Step "quantize-$m-exl3-$b" "models\$m\$m-exl3-${b}bpw\config.json" $exl3 @("quantize", "--model", $m, "--formats", "exl3:$b")
}
Add-Content $status ("done  {0:s}" -f (Get-Date))

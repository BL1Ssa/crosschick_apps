# Salin model TFLite + labels + kalibrasi hasil export ke assets aplikasi Android.
#
#   powershell -File scripts\copy_model_to_android.ps1
#   powershell -File scripts\copy_model_to_android.ps1 -ExportDir training\runs\final\final\export -Quant int8
#
# Model v1.0 punya 2 output (signature `serve`): pastikan kode C++/JNI aplikasi sudah versi yang mendukungnya
# (inference_cpp/src/freshness_classifier.cpp memakai SignatureRunner), kalau tidak aplikasi gagal memuat model.
param(
    [string]$ExportDir = "training\runs\A2_market_final\final\export",
    [ValidateSet("fp16", "int8", "none")]
    [string]$Quant = "fp16"
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Src = Join-Path $Root $ExportDir
$Assets = Join-Path $Root "android\app\src\main\assets"
New-Item -ItemType Directory -Force -Path $Assets | Out-Null

$ModelName = if ($Quant -eq "none") { "freshness_mnv4s_r224.tflite" } else { "freshness_mnv4s_r224_$Quant.tflite" }
foreach ($f in @($ModelName, "labels.txt", "calibration.json")) {
    if (-not (Test-Path (Join-Path $Src $f))) { throw "File tidak ditemukan: $(Join-Path $Src $f)" }
}

Copy-Item (Join-Path $Src $ModelName) (Join-Path $Assets "freshness_model.tflite") -Force
Copy-Item (Join-Path $Src "labels.txt") (Join-Path $Assets "labels.txt") -Force
Copy-Item (Join-Path $Src "calibration.json") (Join-Path $Assets "calibration.json") -Force
Write-Host "Model ($ModelName), labels.txt, dan calibration.json disalin ke $Assets"

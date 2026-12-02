# Salin model TFLite + labels + kalibrasi hasil export ke assets aplikasi Android.
#
#   powershell -File scripts\copy_model_to_android.ps1                  # model A2 fp16 + gerbang FPR 5% (default)
#   powershell -File scripts\copy_model_to_android.ps1 -GateFpr 3       # ambang gerbang lain (1/2/3/5)
#   powershell -File scripts\copy_model_to_android.ps1 -NoGate          # tanpa gerbang (seperti v0.1)
#   powershell -File scripts\copy_model_to_android.ps1 -ExportDir training\runs\final\final\export -Quant int8
#
# Model v1.0 punya 2 output (signature `serve`): pastikan kode C++/JNI aplikasi sudah versi yang mendukungnya
# (inference_cpp/src/freshness_classifier.cpp memakai SignatureRunner), kalau tidak aplikasi gagal memuat model.
#
# Gerbang "bukan ayam" (training/export_gate_tflite.py): chicken_gate.tflite + calibration_fpr<N>.json. File
# kalibrasi gerbang = calibration.json model kesegaran + blok "gate"; skrip ini MENOLAK menyalin bila bagian selain
# "gate" berbeda dari calibration.json export model kesegaran (artinya gerbang diekspor untuk kalibrasi lain →
# jalankan ulang export_gate_tflite.py). Setelah mengganti model, perbarui HistoryRepository.MODEL_VERSION.
param(
    [string]$ExportDir = "training\runs\A2_market_final\final\export",
    [ValidateSet("fp16", "int8", "none")]
    [string]$Quant = "fp16",
    [string]$GateDir = "training\runs\G1_gate\export",
    [ValidateSet(1, 2, 3, 5)]
    [int]$GateFpr = 5,
    [switch]$NoGate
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

$Calibration = Join-Path $Src "calibration.json"
$GateAsset = Join-Path $Assets "chicken_gate.tflite"
if (-not $NoGate) {
    $GateSrc = Join-Path $Root $GateDir
    $GateModel = Join-Path $GateSrc "chicken_gate.tflite"
    $GateCal = Join-Path $GateSrc "calibration_fpr$GateFpr.json"
    foreach ($f in @($GateModel, $GateCal)) {
        if (-not (Test-Path $f)) { throw "File gerbang tidak ditemukan: $f" }
    }
    # Bandingkan isi setelah di-parse ulang (spasi & indentasi diabaikan; urutan kunci tetap harus sama —
    # export_gate_tflite.py menyalin dict kalibrasi apa adanya, jadi urutannya sama).
    $gateJson = Get-Content $GateCal -Raw -Encoding UTF8 | ConvertFrom-Json
    $baseJson = Get-Content $Calibration -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($null -eq $gateJson.gate) { throw "Blok 'gate' tidak ada di $GateCal" }
    $gateJson.PSObject.Properties.Remove("gate")
    $a = ($gateJson | ConvertTo-Json -Depth 10 -Compress)
    $b = ($baseJson | ConvertTo-Json -Depth 10 -Compress)
    if ($a -ne $b) {
        throw "Kalibrasi gerbang ($GateCal) tidak cocok dengan $Calibration selain blok 'gate'. Jalankan ulang training/export_gate_tflite.py."
    }
    $Calibration = $GateCal
}

Copy-Item (Join-Path $Src $ModelName) (Join-Path $Assets "freshness_model.tflite") -Force
Copy-Item (Join-Path $Src "labels.txt") (Join-Path $Assets "labels.txt") -Force
Copy-Item $Calibration (Join-Path $Assets "calibration.json") -Force
if ($NoGate) {
    # Kalibrasi tanpa blok "gate" → aplikasi tidak memuat gerbang; buang file lama agar APK tidak membawa ±5 MB sia-sia.
    if (Test-Path $GateAsset) { Remove-Item $GateAsset -Force }
    Write-Host "Model ($ModelName), labels.txt, dan calibration.json (tanpa gerbang) disalin ke $Assets"
} else {
    Copy-Item $GateModel $GateAsset -Force
    Write-Host "Model ($ModelName), labels.txt, chicken_gate.tflite, dan calibration_fpr$GateFpr.json (sebagai calibration.json) disalin ke $Assets"
}

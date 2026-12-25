$ErrorActionPreference = "Stop"

New-Item -ItemType Directory -Force -Path "models\whisper" | Out-Null

function Get-FileIfMissing($Url, $Dest) {
    if (Test-Path $Dest) {
        Write-Host "[skip] $Dest already exists"
        return
    }
    Write-Host "[download] $Dest ..."
    Invoke-WebRequest -Uri $Url -OutFile $Dest
}

# 1. MobileCLIP2-S0 ONNX (FP32 vision + FP32 text + CLIP BPE tokenizer)
$clipBase = "https://huggingface.co/felixhrdyn/mobileclip2-s0-onnx/resolve/main"
Get-FileIfMissing "$clipBase/vision_model.onnx?download=true" "models\vision_model.onnx"
Get-FileIfMissing "$clipBase/text_model.onnx?download=true"   "models\text_model.onnx"
Get-FileIfMissing "$clipBase/tokenizer.json?download=true"    "models\tokenizer.json"

# 2. Whisper.cpp Windows x64 CLI (keeps only whisper-cli.exe + required DLLs)
if (-not (Test-Path "models\whisper\whisper-cli.exe")) {
    $zip = "models\whisper\whisper-bin-x64.zip"
    Write-Host "[download] whisper.cpp b5907 Windows x64..."
    Invoke-WebRequest -Uri "https://github.com/ggml-org/whisper.cpp/releases/download/b5907/whisper-bin-x64.zip" -OutFile $zip
    Expand-Archive -Path $zip -DestinationPath "models\whisper" -Force
    Remove-Item $zip
    if (Test-Path "models\whisper\Release") {
        Move-Item "models\whisper\Release\*" "models\whisper\" -Force
        Remove-Item "models\whisper\Release"
    }
    # Drop unused test/demo executables to keep models/whisper clean
    Get-ChildItem "models\whisper\*.exe" | Where-Object { $_.Name -ne "whisper-cli.exe" } | Remove-Item -Force
} else {
    Write-Host "[skip] models\whisper\whisper-cli.exe already exists"
}

# 3. Whisper quantized base.en model (~57 MB)
Get-FileIfMissing "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en-q5_1.bin?download=true" "models\whisper\ggml-base.en-q5_1.bin"

Write-Host "`nDone! Ready to run VeloSlab."
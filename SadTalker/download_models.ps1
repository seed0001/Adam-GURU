# SadTalker model download script for Windows
# Run: powershell -ExecutionPolicy Bypass -File download_models.ps1

$ErrorActionPreference = "Stop"
$base = $PSScriptRoot
$checkpoints = Join-Path $base "checkpoints"
$gfpgan = Join-Path $base "gfpgan\weights"

New-Item -ItemType Directory -Force -Path $checkpoints | Out-Null
New-Item -ItemType Directory -Force -Path $gfpgan | Out-Null

$files = @(
    @{
        url = "https://github.com/OpenTalker/SadTalker/releases/download/v0.0.2-rc/mapping_00109-model.pth.tar"
        out = Join-Path $checkpoints "mapping_00109-model.pth.tar"
    },
    @{
        url = "https://github.com/OpenTalker/SadTalker/releases/download/v0.0.2-rc/mapping_00229-model.pth.tar"
        out = Join-Path $checkpoints "mapping_00229-model.pth.tar"
    },
    @{
        url = "https://github.com/OpenTalker/SadTalker/releases/download/v0.0.2-rc/SadTalker_V0.0.2_256.safetensors"
        out = Join-Path $checkpoints "SadTalker_V0.0.2_256.safetensors"
    },
    @{
        url = "https://github.com/xinntao/facexlib/releases/download/v0.1.0/alignment_WFLW_4HG.pth"
        out = Join-Path $gfpgan "alignment_WFLW_4HG.pth"
    },
    @{
        url = "https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth"
        out = Join-Path $gfpgan "detection_Resnet50_Final.pth"
    },
    @{
        url = "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth"
        out = Join-Path $gfpgan "GFPGANv1.4.pth"
    },
    @{
        url = "https://github.com/xinntao/facexlib/releases/download/v0.2.2/parsing_parsenet.pth"
        out = Join-Path $gfpgan "parsing_parsenet.pth"
    }
)

foreach ($f in $files) {
    if (Test-Path $f.out) {
        Write-Host "OK (exists): $($f.out)"
    } else {
        Write-Host "Downloading: $($f.url)"
        Invoke-WebRequest -Uri $f.url -OutFile $f.out -UseBasicParsing
        Write-Host "Saved: $($f.out)"
    }
}

Write-Host "`nDone. Run: python inference.py --driven_audio <audio.wav> --source_image <image.png> --enhancer gfpgan"

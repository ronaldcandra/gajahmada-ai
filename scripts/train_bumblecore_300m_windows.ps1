
#Requires -Version 5.1

<#
.SYNOPSIS
    BumbleCore 300M Windows 11 Training Launcher

.DESCRIPTION
    - Windows 11 / PowerShell 5.1 / PowerShell 7
    - NVIDIA GPU verification
    - Python 3.11 or 3.12
    - Isolated virtual environment
    - PyTorch CUDA 12.4
    - Hugging Face authentication
    - Trainer syntax and preflight checks
    - Local checkpoint directory
    - Automatic HF upload every 25 steps and 10% milestones

.EXAMPLES
    .\train_bumblecore_300m_windows.ps1

    .\train_bumblecore_300m_windows.ps1 -TargetTokens 100000000

    .\train_bumblecore_300m_windows.ps1 -ResumeLocal

    .\train_bumblecore_300m_windows.ps1 -TrainerArgs @(
        "--micro-batch-size", "1",
        "--grad-accum", "16",
        "--seq-len", "1024"
    )

    .\train_bumblecore_300m_windows.ps1 -NoPush
#>

[CmdletBinding()]
param(
    [ValidateRange(1, 2000000000)]
    [int]$TargetTokens = 50000000,

    [string[]]$TrainerArgs = @(),

    [string]$RepoId = "Hoedhud/GNNM_bumblecore_300m",

    [string]$Pin = "204dc82d2e38f5a9bd53bb20dcc8b321e24882b4",

    [string]$RepoUrl = "https://raw.githubusercontent.com/hoed/gajahmada-ai",

    [string]$WorkDir = "",

    [switch]$ResumeLocal,

    [switch]$SkipDependencyInstall,

    [switch]$NoPush
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = "Stop"


# ============================================================
# FUNCTIONS
# ============================================================

function Write-Step {
    param([string]$Message)

    Write-Host ""
    Write-Host "==================================================" -ForegroundColor DarkGray
    Write-Host " $Message" -ForegroundColor Cyan
    Write-Host "==================================================" -ForegroundColor DarkGray
}


function Invoke-Checked {
    param(
        [string]$FilePath,
        [string[]]$ArgumentList,
        [string]$FailureMessage
    )

    & $FilePath @ArgumentList

    $exitCode = $LASTEXITCODE

    if ($exitCode -ne 0) {
        throw "$FailureMessage (exit code: $exitCode)"
    }
}


function Get-PythonCommand {

    $pythonCmd = Get-Command python -ErrorAction SilentlyContinue

    if ($pythonCmd) {
        return $pythonCmd.Source
    }

    $pyCmd = Get-Command py -ErrorAction SilentlyContinue

    if ($pyCmd) {
        return $pyCmd.Source
    }

    throw "Python tidak ditemukan. Install Python 3.11 atau 3.12."
}


function Test-PythonVersion {
    param([string]$PythonExe)

    $versionText = & $PythonExe -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')"

    if ($LASTEXITCODE -ne 0) {
        throw "Tidak dapat membaca versi Python."
    }

    $version = [version]$versionText.Trim()

    if (
        $version.Major -ne 3 -or
        $version.Minor -lt 11 -or
        $version.Minor -gt 12
    ) {
        throw "Python $version tidak didukung. Gunakan Python 3.11 atau 3.12."
    }

    Write-Host "[OK] Python $version" -ForegroundColor Green
}


function Test-NvidiaGpu {

    $nvidia = Get-Command nvidia-smi -ErrorAction SilentlyContinue

    if (-not $nvidia) {
        throw "nvidia-smi tidak ditemukan. Periksa NVIDIA driver dan PATH."
    }

    $gpuInfo = & $nvidia.Source --query-gpu=name, memory.total --format=csv, noheader

    if ($LASTEXITCODE -ne 0 -or -not $gpuInfo) {
        throw "NVIDIA GPU tidak terdeteksi."
    }

    Write-Host "[OK] GPU: $($gpuInfo -join '; ')" -ForegroundColor Green
}


function Get-HuggingFaceToken {

    if (-not [string]::IsNullOrWhiteSpace($env:HF_TOKEN)) {
        return $env:HF_TOKEN.Trim()
    }

    Write-Host "HF_TOKEN belum tersedia." -ForegroundColor Yellow

    $secure = Read-Host "Masukkan Hugging Face WRITE token" -AsSecureString

    if (-not $secure -or $secure.Length -eq 0) {
        throw "HF_TOKEN wajib untuk upload. Gunakan -NoPush jika ingin training offline."
    }

    $ptr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)

    try {
        return [Runtime.InteropServices.Marshal]::PtrToStringBSTR($ptr).Trim()
    }
    finally {
        [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($ptr)
    }
}


function Test-HuggingFaceToken {
    param(
        [string]$PythonExe,
        [string]$Token
    )

    $env:HF_TOKEN = $Token

    $checkCode = @'
import os
from huggingface_hub import HfApi

token = os.environ.get("HF_TOKEN")

if not token:
    raise SystemExit("HF_TOKEN missing")

info = HfApi(token=token).whoami()

print(
    "[OK] Hugging Face authenticated as:",
    info.get("name") or info.get("fullname") or "authenticated user"
)
'@

    & $PythonExe -c $checkCode

    if ($LASTEXITCODE -ne 0) {
        throw "Autentikasi Hugging Face gagal. Periksa token dan izin akun."
    }
}


# ============================================================
# 1. WINDOWS CHECK
# ============================================================

Write-Host ""
Write-Host "=== BUMBLECORE 300M WINDOWS TRAINING ===" -ForegroundColor Green

if ($env:OS -ne "Windows_NT") {
    throw "TRAINING_HOST_FORBIDDEN: launcher hanya untuk Windows."
}

if ($PSVersionTable.PSVersion.Major -lt 5) {
    throw "PowerShell 5.1 atau lebih baru diperlukan."
}

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = Split-Path -Parent $scriptDir

$trainer = Join-Path $scriptDir "train_bumblecore_300m_local.py"

$packageDir = Join-Path $repoRoot "gajahmada_ai"

if (-not (Test-Path $packageDir -PathType Container)) {
    throw "Folder gajahmada_ai tidak ditemukan. Jalankan script dari repository lengkap."
}

Write-Host "[OK] Repository: $repoRoot"


# ============================================================
# 2. GPU CHECK
# ============================================================

Write-Step "Memeriksa NVIDIA GPU"

Test-NvidiaGpu


# ============================================================
# 3. PYTHON CHECK
# ============================================================

Write-Step "Memeriksa Python"

$systemPython = Get-PythonCommand

Test-PythonVersion -PythonExe $systemPython


# ============================================================
# 4. VIRTUAL ENVIRONMENT
# ============================================================

Write-Step "Menyiapkan virtual environment"

$venvDir = Join-Path $scriptDir ".venv-bumblecore"

$venvPython = Join-Path $venvDir "Scripts\python.exe"

if (-not (Test-Path $venvPython)) {

    Write-Host "[SETUP] Membuat virtual environment..."

    Invoke-Checked `
        -FilePath $systemPython `
        -ArgumentList @("-m", "venv", $venvDir) `
        -FailureMessage "Gagal membuat virtual environment."
}

if (-not (Test-Path $venvPython)) {
    throw "Virtual environment gagal dibuat."
}

Test-PythonVersion -PythonExe $venvPython

Invoke-Checked `
    -FilePath $venvPython `
    -ArgumentList @("-m", "pip", "install", "--upgrade", "pip") `
    -FailureMessage "Gagal memperbarui pip."


# ============================================================
# 5. DEPENDENCIES
# ============================================================

if (-not $SkipDependencyInstall) {

    Write-Step "Memasang PyTorch CUDA dan dependencies"

    Write-Host "[INSTALL] PyTorch CUDA 12.4"

    Invoke-Checked `
        -FilePath $venvPython `
        -ArgumentList @(
        "-m", "pip", "install", "--upgrade",
        "torch",
        "--index-url",
        "https://download.pytorch.org/whl/cu124"
    ) `
        -FailureMessage "Instalasi PyTorch CUDA gagal."


    Write-Host "[INSTALL] Dataset dan Hugging Face dependencies"

    Invoke-Checked `
        -FilePath $venvPython `
        -ArgumentList @(
        "-m", "pip", "install", "--upgrade",
        "datasets>=3.0.0",
        "safetensors>=0.4.3",
        "huggingface_hub>=0.25.0",
        "httpx>=0.27.0",
        "PyYAML>=6.0"
    ) `
        -FailureMessage "Instalasi dependencies gagal."
}
else {

    Write-Host "[SKIP] Dependency installation dilewati."
}


# ============================================================
# 6. CUDA VALIDATION
# ============================================================

Write-Step "Memvalidasi PyTorch CUDA"

$cudaCheck = @'
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print(
        "VRAM:",
        round(
            torch.cuda.get_device_properties(0).total_memory / 1e9,
            2
        ),
        "GB"
    )
'@

& $venvPython -c $cudaCheck

if ($LASTEXITCODE -ne 0) {
    throw "Pemeriksaan PyTorch gagal."
}

$cudaAvailable = & $venvPython -c "import torch; print('yes' if torch.cuda.is_available() else 'no')"

if ($LASTEXITCODE -ne 0 -or $cudaAvailable.Trim() -ne "yes") {
    throw "PyTorch tidak dapat menggunakan CUDA. Periksa NVIDIA driver."
}


# ============================================================
# 7. TRAINER FILE
# ============================================================

Write-Step "Memeriksa Python trainer"

if (-not (Test-Path $trainer -PathType Leaf)) {

    $trainerUrl = "$RepoUrl/$Pin/scripts/train_bumblecore_300m_local.py"

    Write-Host "[DOWNLOAD] $trainerUrl"

    Invoke-WebRequest `
        -Uri $trainerUrl `
        -OutFile $trainer `
        -UseBasicParsing
}

if (-not (Test-Path $trainer)) {
    throw "File train_bumblecore_300m_local.py tidak ditemukan."
}

Invoke-Checked `
    -FilePath $venvPython `
    -ArgumentList @("-m", "py_compile", $trainer) `
    -FailureMessage "Syntax Python trainer tidak valid."


# ============================================================
# 8. HUGGING FACE AUTHENTICATION
# ============================================================

if (-not $NoPush) {

    Write-Step "Memvalidasi Hugging Face"

    $hfToken = Get-HuggingFaceToken

    Test-HuggingFaceToken `
        -PythonExe $venvPython `
        -Token $hfToken
}
else {

    Write-Host "[WARNING] HF upload dinonaktifkan." -ForegroundColor Yellow
}


# ============================================================
# 9. WORK DIRECTORY
# ============================================================

if ([string]::IsNullOrWhiteSpace($WorkDir)) {

    $WorkDir = Join-Path $scriptDir "runs\bumblecore_windows"
}

$WorkDir = [System.IO.Path]::GetFullPath($WorkDir)

New-Item `
    -ItemType Directory `
    -Force `
    -Path $WorkDir | Out-Null


# ============================================================
# 10. BUILD TRAINER ARGUMENTS
# ============================================================

$trainerArgList = @(
    "--repo-id", $RepoId,
    "--target-tokens", "$TargetTokens",
    "--work-dir", $WorkDir,
    "--log-every-steps", "1",
    "--push-every-steps", "25"
)

if ($ResumeLocal) {
    $trainerArgList += "--resume-local"
}

if ($NoPush) {
    $trainerArgList += "--no-push"
}
else {
    $trainerArgList += "--push"
}

if ($TrainerArgs -and $TrainerArgs.Count -gt 0) {
    $trainerArgList += $TrainerArgs
}


# ============================================================
# 11. CONFIGURATION SUMMARY
# ============================================================

Write-Step "Konfigurasi Training"

Write-Host "Repository       : $RepoId"
Write-Host "Target tokens    : $TargetTokens"
Write-Host "Work directory   : $WorkDir"
Write-Host "Resume local     : $ResumeLocal"
Write-Host "HF upload        : $(-not $NoPush)"
Write-Host "Upload interval  : 25 steps + 10% milestones"
Write-Host "Additional args  : $($TrainerArgs -join ' ')"


# ============================================================
# 12. TRAINER PREFLIGHT
# ============================================================

Write-Step "Menjalankan preflight"

Invoke-Checked `
    -FilePath $venvPython `
    -ArgumentList @($trainer, "--dry-run-check") `
    -FailureMessage "Trainer preflight gagal."


# ============================================================
# 13. START TRAINING
# ============================================================

Write-Step "MEMULAI BUMBLECORE 300M TRAINING"

Write-Host "Checkpoint lokal: $WorkDir"
Write-Host "Tekan Ctrl+C untuk menghentikan training."

& $venvPython $trainer @trainerArgList

$trainingExitCode = $LASTEXITCODE

if ($trainingExitCode -ne 0) {

    throw "Training berhenti dengan exit code $trainingExitCode. Periksa log dan checkpoint."
}


# ============================================================
# 14. COMPLETED
# ============================================================

Write-Host ""
Write-Host "============================================" -ForegroundColor Green
Write-Host " BUMBLECORE TRAINING COMPLETED" -ForegroundColor Green
Write-Host "============================================" -ForegroundColor Green

Write-Host "HF Repository : $RepoId"
Write-Host "Work Directory: $WorkDir"

if ($NoPush) {
    Write-Host "HF Upload      : Disabled"
}
else {
    Write-Host "HF Upload      : Enabled"
}

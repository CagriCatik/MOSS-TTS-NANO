<#
.SYNOPSIS
    Run the MOSS-TTS-Nano finetuning pipeline (prepare + train).
    PowerShell port of run_train.sh — run from the repo root.

.PARAMETER RawJsonl
    Path to the raw training JSONL (output of scripts/segment_to_jsonl.py).

.PARAMETER PreparedJsonl
    Path where the codec-encoded JSONL will be written.

.PARAMETER TrainJsonl
    Override the JSONL passed to sft.py. Defaults to PreparedJsonl (or its shard glob).

.PARAMETER OutputDir
    Checkpoint output directory.

.PARAMETER ModelPath
    Local path or HF repo id for MOSS-TTS-Nano.

.PARAMETER CodecPath
    Local path or HF repo id for MOSS-Audio-Tokenizer-Nano.

.PARAMETER PrepDevice
    Device for codec encoding. "auto" follows Accelerate.

.PARAMETER AccelerateConfigFile
    Path to an accelerate config file (e.g. for multi-GPU DDP).

.PARAMETER SkipPrepare
    Skip the prepare_data.py step.

.PARAMETER TrainExtraArgs
    Extra arguments forwarded to sft.py (space-separated string).

.PARAMETER PrepExtraArgs
    Extra arguments forwarded to prepare_data.py.

.PARAMETER PrepAccelerateArgs
    Extra accelerate launch arguments for the prepare step.

.PARAMETER TrainAccelerateArgs
    Extra accelerate launch arguments for the train step.

.EXAMPLE
    # Single GPU, all defaults:
    .\finetuning\run_train.ps1 `
        -RawJsonl    data/german/german_train.jsonl `
        -PreparedJsonl data/german/german_train_prepared.jsonl `
        -OutputDir   output/de_v6 `
        -TrainExtraArgs "--config finetuning/configs/sft_de_v6.yaml"

.EXAMPLE
    # Skip prepare (already encoded), multi-GPU:
    .\finetuning\run_train.ps1 `
        -SkipPrepare `
        -TrainJsonl  data/german/german_train_prepared.jsonl `
        -OutputDir   output/de_v6 `
        -AccelerateConfigFile path/to/accelerate.yaml
#>
param(
    [string]$ModelPath            = "",
    [string]$CodecPath            = "",
    [string]$RawJsonl             = "data/german/german_train.jsonl",
    [string]$PreparedJsonl        = "data/german/german_train_prepared.jsonl",
    [string]$TrainJsonl           = "",
    [string]$OutputDir            = "output/moss_tts_nano_sft",
    [string]$PrepDevice           = "auto",
    [string]$AccelerateConfigFile = "",
    [switch]$SkipPrepare,
    [string]$PrepExtraArgs        = "",
    [string]$TrainExtraArgs       = "--per-device-batch-size 1 --gradient-accumulation-steps 8 --learning-rate 1e-5 --num-epochs 3 --mixed-precision bf16 --max-length 1024 --channelwise-loss-weight 1,32",
    [string]$PrepAccelerateArgs   = "",
    [string]$TrainAccelerateArgs  = ""
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path $PSScriptRoot -Parent

# Resolve defaults that depend on repo root
if (-not $ModelPath) { $ModelPath = Join-Path $RepoRoot "models\MOSS-TTS-Nano" }
if (-not $CodecPath) { $CodecPath = Join-Path $RepoRoot "models\MOSS-Audio-Tokenizer-Nano" }

$PythonBin = if ($env:PYTHON_BIN) { $env:PYTHON_BIN } else { "python" }
# Use "python -m accelerate" so it finds accelerate in the active venv/env.
# Override with $env:ACCELERATE_BIN if you need a specific accelerate binary.
$AccelerateLaunch = if ($env:ACCELERATE_BIN) { @($env:ACCELERATE_BIN, "launch") } else { @($PythonBin, "-m", "accelerate.commands.launch") }

function Get-ShardGlob([string]$Path) {
    $dir  = Split-Path $Path -Parent
    $file = Split-Path $Path -Leaf
    if ($file -match '\.') {
        $dot  = $file.IndexOf('.')
        $stem = $file.Substring(0, $dot)
        $suf  = $file.Substring($dot)
        return "$dir\$stem.rank*$suf"
    }
    return "$Path.rank*"
}

function Invoke-Checked {
    param([string[]]$Cmd)
    Write-Host "> $($Cmd -join ' ')" -ForegroundColor Cyan
    & $Cmd[0] $Cmd[1..($Cmd.Length - 1)]
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Command failed with exit code $LASTEXITCODE"
        exit $LASTEXITCODE
    }
}

# ── Resolve TRAIN_JSONL ──────────────────────────────────────────────────────
if (-not $TrainJsonl) {
    $TrainJsonl = $PreparedJsonl
    if ($PrepAccelerateArgs) {
        $TrainJsonl = Get-ShardGlob $PreparedJsonl
    } elseif (-not (Test-Path $PreparedJsonl)) {
        $glob = Get-ShardGlob $PreparedJsonl
        if (Get-Item $glob -ErrorAction SilentlyContinue) {
            $TrainJsonl = $glob
        }
    }
}

# ── Step 1: prepare_data.py ──────────────────────────────────────────────────
if (-not $SkipPrepare) {
    Write-Host "`n═══ prepare_data.py ═══════════════════════════════════════" -ForegroundColor Yellow

    $prepScript = Join-Path $RepoRoot "finetuning\prepare_data.py"
    $prepArgs   = @(
        $prepScript,
        "--codec-path",    $CodecPath,
        "--device",        $PrepDevice,
        "--input-jsonl",   $RawJsonl,
        "--output-jsonl",  $PreparedJsonl
    )
    if ($PrepExtraArgs) { $prepArgs += ($PrepExtraArgs -split '\s+') }

    if ($PrepAccelerateArgs) {
        $accArgs = $PrepAccelerateArgs -split '\s+'
        Invoke-Checked ($AccelerateLaunch + $accArgs + $prepArgs)
    } else {
        Invoke-Checked (@($PythonBin) + $prepArgs)
    }
}

# ── Step 2: sft.py ──────────────────────────────────────────────────────────
Write-Host "`n═══ sft.py (training) ═══════════════════════════════════════" -ForegroundColor Yellow

$sftScript = Join-Path $RepoRoot "finetuning\sft.py"
$trainArgs = @(
    $sftScript,
    "--model-path",  $ModelPath,
    "--codec-path",  $CodecPath,
    "--train-jsonl", $TrainJsonl,
    "--output-dir",  $OutputDir
)
if ($TrainExtraArgs) { $trainArgs += ($TrainExtraArgs -split '\s+') }

$accLaunchArgs = $AccelerateLaunch
if ($AccelerateConfigFile) { $accLaunchArgs += "--config_file", $AccelerateConfigFile }
if ($TrainAccelerateArgs)  { $accLaunchArgs += ($TrainAccelerateArgs -split '\s+') }

Invoke-Checked ($accLaunchArgs + $trainArgs)

Write-Host "`nDone." -ForegroundColor Green

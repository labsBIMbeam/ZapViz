param(
    [ValidateSet("fast", "balanced", "quality14b")]
    [string]$Profile = "balanced",

    [string]$ModelsRoot = "G:\Tools\StreamDiffusionV2",
    [string]$Image = "zapviz-streamdiffusionv2:local",
    [string]$Name = "streamdiffusionv2",
    [int]$Port = 7863,
    [string]$ShmSize = "16g",
    [string]$LogFile = "logs\streamdiffusionv2.log",
    [switch]$Build,
    [switch]$Logs,
    [switch]$RemoveOnExit,
    [switch]$Attached
)

$ErrorActionPreference = "Stop"

function Convert-ToWslPath {
    param([string]$Path)
    if ($Path.StartsWith("/")) {
        return $Path
    }
    $resolved = (Resolve-Path -LiteralPath $Path).Path
    if ($resolved -match "^([A-Za-z]):\\(.*)$") {
        $drive = $Matches[1].ToLowerInvariant()
        $tail = $Matches[2] -replace "\\", "/"
        return "/mnt/$drive/$tail"
    }
    return $resolved
}

function Test-RequiredPath {
    param([string]$Path)
    if ($Path.StartsWith("/")) {
        & wsl -d Ubuntu -- test -e $Path
        if ($LASTEXITCODE -ne 0) {
            throw "Missing required WSL model path: $Path"
        }
        return
    }
    if (-not (Test-Path -LiteralPath $Path)) {
        throw "Missing required model path: $Path"
    }
}

function Join-ModelPath {
    param(
        [string]$Root,
        [string]$Child
    )
    if ($Root.StartsWith("/")) {
        return "$Root/$Child"
    }
    return Join-Path $Root $Child
}

function Quote-BashArg {
    param([string]$Value)
    return "'" + ($Value -replace "'", "'\''") + "'"
}

$profileEnv = switch ($Profile) {
    "fast" {
        @{
            MODEL_TYPE = "T2V-1.3B"
            STEP = "1"
            USE_TAEHV = "1"
            FAST = "0"
        }
    }
    "balanced" {
        @{
            MODEL_TYPE = "T2V-1.3B"
            STEP = "2"
            USE_TAEHV = "1"
            FAST = "0"
        }
    }
    "quality14b" {
        @{
            MODEL_TYPE = "T2V-14B"
            STEP = "2"
            USE_TAEHV = "1"
            FAST = "0"
        }
    }
}

Test-RequiredPath (Join-ModelPath $ModelsRoot "wan_models")
Test-RequiredPath (Join-ModelPath $ModelsRoot "ckpts")

if ($profileEnv.MODEL_TYPE -eq "T2V-14B") {
    Test-RequiredPath (Join-ModelPath $ModelsRoot "wan_models/Wan2.1-T2V-14B")
    Test-RequiredPath (Join-ModelPath $ModelsRoot "ckpts/wan_causal_dmd_v2v_14b/model.pt")
} else {
    Test-RequiredPath (Join-ModelPath $ModelsRoot "wan_models/Wan2.1-T2V-1.3B")
    Test-RequiredPath (Join-ModelPath $ModelsRoot "ckpts/wan_causal_dmd_v2v/model.pt")
}

if ($profileEnv.USE_TAEHV -eq "1") {
    Test-RequiredPath (Join-ModelPath $ModelsRoot "ckpts/taew2_1.pth")
}

$repoWsl = Convert-ToWslPath (Get-Location).Path
$modelsWsl = Convert-ToWslPath $ModelsRoot

if ($Build) {
    $buildCommand = "cd '$repoWsl' && " +
        "docker build -f docker/streamdiffusionv2.Dockerfile -t '$Image' ."
    & wsl -d Ubuntu -- bash -lc $buildCommand
}

$existing = & wsl -d Ubuntu -- docker ps -aq --filter "name=^/$Name$"
if ($existing) {
    & wsl -d Ubuntu -- docker rm -f $Name | Out-Null
}

$runMode = if ($Attached) { @() } else { @("-d") }
$dockerArgs = @(
    "docker", "run"
) + $runMode + @(
    "--name", $Name,
    "--gpus", "all",
    "--shm-size", $ShmSize,
    "-p", "${Port}:7860",
    "-v", "${modelsWsl}:/models:ro",
    "-e", "MODEL_TYPE=$($profileEnv.MODEL_TYPE)",
    "-e", "STEP=$($profileEnv.STEP)",
    "-e", "USE_TAEHV=$($profileEnv.USE_TAEHV)",
    "-e", "FAST=$($profileEnv.FAST)",
    "-e", "GPU_IDS=0",
    "-e", "NUM_GPUS=1",
    "-e", "MAX_QUEUE_SIZE=1",
    "-e", "TIMEOUT=0",
    "-e", "STARTUP_TIMEOUT_SECONDS=900",
    "-e", "TORCHINDUCTOR_COMPILE_THREADS=2",
    "-e", "OMP_NUM_THREADS=4",
    "-e", "MKL_NUM_THREADS=4",
    "-e", "CUDA_MODULE_LOADING=LAZY",
    "-e", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
    $Image,
    "demo"
)

if ($RemoveOnExit -or $Attached) {
    $dockerArgs = $dockerArgs[0..1] + "--rm" + $dockerArgs[2..($dockerArgs.Count - 1)]
}

if ($Attached) {
    $logPath = Join-Path (Get-Location) $LogFile
    $logDir = Split-Path -Parent $logPath
    if ($logDir) {
        New-Item -ItemType Directory -Force $logDir | Out-Null
    }

    $tmpDir = Join-Path (Get-Location) ".test_tmp"
    New-Item -ItemType Directory -Force $tmpDir | Out-Null
    $runnerPath = Join-Path $tmpDir "streamdiffusionv2_attached.sh"
    $dockerCommand = ($dockerArgs | ForEach-Object { Quote-BashArg $_ }) -join " "
    $runnerContent = @(
        "#!/usr/bin/env bash"
        "set -euo pipefail"
        "exec $dockerCommand 2>&1"
    ) -join "`n"
    [System.IO.File]::WriteAllText(
        $runnerPath,
        $runnerContent + "`n",
        [System.Text.Encoding]::ASCII
    )

    $runnerWsl = Convert-ToWslPath $runnerPath
    $wslArgs = @("-d", "Ubuntu", "--", "bash", $runnerWsl)

    Start-Process `
        -FilePath "wsl.exe" `
        -ArgumentList $wslArgs `
        -WindowStyle Hidden `
        -RedirectStandardOutput $logPath
} else {
    & wsl -d Ubuntu -- @dockerArgs
}

Write-Host "StreamDiffusionV2 profile '$Profile' started on http://localhost:$Port"
Write-Host "Container: $Name"

if ($Logs) {
    & wsl -d Ubuntu -- docker logs -f $Name
}

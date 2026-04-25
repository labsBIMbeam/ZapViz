param(
    [string]$TargetImage,
    [string]$LocalImage = "zapviz-streamdiffusionv2:local",
    [switch]$Build,
    [switch]$Push
)

$ErrorActionPreference = "Stop"

if (-not $TargetImage) {
    throw "TargetImage is required, for example ghcr.io/YOUR_ORG/zapviz-streamdiffusionv2:latest"
}

function Convert-ToWslPath {
    param([string]$Path)
    $resolved = (Resolve-Path -LiteralPath $Path).Path
    if ($resolved -match "^([A-Za-z]):\\(.*)$") {
        $drive = $Matches[1].ToLowerInvariant()
        $tail = $Matches[2] -replace "\\", "/"
        return "/mnt/$drive/$tail"
    }
    return $resolved
}

$repoWsl = Convert-ToWslPath (Get-Location).Path

if ($Build) {
    $buildCommand = "cd '$repoWsl' && " +
        "docker build -f docker/streamdiffusionv2.Dockerfile -t '$LocalImage' ."
    & wsl -d Ubuntu -- bash -lc $buildCommand
}

& wsl -d Ubuntu -- docker tag $LocalImage $TargetImage

if ($Push) {
    & wsl -d Ubuntu -- docker push $TargetImage
}

Write-Host "Prepared image: $TargetImage"

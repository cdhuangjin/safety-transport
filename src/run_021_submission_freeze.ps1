param(
    [int]$Seed = 41,
    [string]$OutputRoot = "05_运行记录/021_imagenet_r_crossdomain_submission"
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot

Write-Host "[021] Submission freeze: ImageNet-R completion"
Write-Host "[021] Seed: $Seed"
Write-Host "[021] Output: $OutputRoot"

$runner = Join-Path $PSScriptRoot 'run_021_submission_seed.py'
python $runner --seed $Seed
if ($LASTEXITCODE -ne 0) {
    throw "ImageNet-R seed $Seed failed with exit code $LASTEXITCODE"
}

Write-Host "[021] Raw runs completed. Rebuild canonical tables before writing conclusions."
Write-Host "[021] Do not overwrite the existing crossdomain results until mapping and manifests are checked."

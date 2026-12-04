param(
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$FeedCheckout,
    [Parameter(Mandatory=$true)][string]$StandardPrevious,
    [Parameter(Mandatory=$true)][string]$CudaPrevious,
    [Parameter(Mandatory=$true)][string]$StandardBuild,
    [Parameter(Mandatory=$true)][string]$CudaBuild,
    [Parameter(Mandatory=$true)][string]$StageRoot,
    [switch]$Publish
)
$ErrorActionPreference = "Stop"
$Python = (Resolve-Path -LiteralPath $Python).Path
$FeedCheckout = (Resolve-Path -LiteralPath $FeedCheckout).Path
$StandardPrevious = (Resolve-Path -LiteralPath $StandardPrevious).Path
$CudaPrevious = (Resolve-Path -LiteralPath $CudaPrevious).Path
$StandardBuild = (Resolve-Path -LiteralPath $StandardBuild).Path
$CudaBuild = (Resolve-Path -LiteralPath $CudaBuild).Path
$StageRoot = [IO.Path]::GetFullPath($StageRoot)
if ((git -C $FeedCheckout branch --show-current) -ne "update-feed") {
    throw "Use a separate checkout of the update-feed branch."
}
if (git -C $FeedCheckout status --porcelain) {
    throw "The update-feed checkout must be clean before preparing a new revision."
}
if (Test-Path -LiteralPath $StageRoot) { throw "Choose a new stage directory." }
New-Item -ItemType Directory -Path $StageRoot | Out-Null
Push-Location -LiteralPath $PSScriptRoot
try {
    foreach ($edition in @("standard", "cuda")) {
        $old = if ($edition -eq "standard") { $StandardPrevious } else { $CudaPrevious }
        $build = if ($edition -eq "standard") { $StandardBuild } else { $CudaBuild }
        $stage = Join-Path $StageRoot $edition
        & $Python -c 'from pathlib import Path; import sys; from deployment.release_bundle import stage_release; stage_release(Path(sys.argv[1]), Path(sys.argv[2]))' $build $stage
        if ($LASTEXITCODE -ne 0) { throw "Stage failed for $edition" }
        & $Python -m deployment.repository_feed $FeedCheckout $old $stage
        if ($LASTEXITCODE -ne 0) { throw "Patch generation failed for $edition" }
    }
} finally { Pop-Location }
git -C $FeedCheckout add -- manifest.json packages
if ($LASTEXITCODE -ne 0) { throw "Could not stage feed files" }
if ($Publish) {
    git -C $FeedCheckout commit -m "Publish repository update"
    if ($LASTEXITCODE -ne 0) { throw "Could not commit feed" }
    git -C $FeedCheckout push origin update-feed
    if ($LASTEXITCODE -ne 0) { throw "Could not push feed" }
} else {
    Write-Output "Patches are staged in the feed checkout. Review before committing and pushing."
}

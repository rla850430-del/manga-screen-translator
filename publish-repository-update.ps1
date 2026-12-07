# Prepare one edition's repository update (content-addressed patch) in its update-feed checkout.
# Each edition publishes from its own distribution repository (app/editions.py):
#   standard -> manga-screen-translator, cuda -> manga-screen-translator-nvidia,
#   rocm -> manga-screen-translator-amd-rocm.
# -LegacyFeed allows the source repository's feed for another edition. Use it once, for the
# migration patch that moves apps released before the split (v0.8.6 and older) to v0.8.7.
param(
    [Parameter(Mandatory=$true)][ValidateSet("standard", "cuda", "rocm")][string]$Edition,
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$FeedCheckout,
    [Parameter(Mandatory=$true)][string]$Previous,
    [Parameter(Mandatory=$true)][string]$Build,
    [Parameter(Mandatory=$true)][string]$StageRoot,
    [switch]$LegacyFeed,
    [switch]$Publish
)
$ErrorActionPreference = "Stop"
$Python = (Resolve-Path -LiteralPath $Python).Path
$FeedCheckout = (Resolve-Path -LiteralPath $FeedCheckout).Path
$Previous = (Resolve-Path -LiteralPath $Previous).Path
$Build = (Resolve-Path -LiteralPath $Build).Path
$StageRoot = [IO.Path]::GetFullPath($StageRoot)
if ((git -C $FeedCheckout branch --show-current) -ne "update-feed") {
    throw "Use a separate checkout of the update-feed branch."
}
if (git -C $FeedCheckout status --porcelain) {
    throw "The update-feed checkout must be clean before preparing a new revision."
}
Push-Location -LiteralPath $PSScriptRoot
try {
    # No double quotes inside -c: Windows PowerShell 5.1 strips them from native arguments.
    $lookupArgs = @($Edition) + @(if ($LegacyFeed) { "legacy" })
    $expected = & $Python -c 'import sys; from app.editions import SOURCE_REPOSITORY, lookup; print(SOURCE_REPOSITORY if len(sys.argv) > 2 else lookup(sys.argv[1]).repository)' @lookupArgs
    if ($LASTEXITCODE -ne 0) { throw "Unknown edition $Edition" }
} finally { Pop-Location }
$origin = (git -C $FeedCheckout remote get-url origin) -replace '\.git$', ''
if (-not $origin.EndsWith("/$expected", [StringComparison]::OrdinalIgnoreCase)) {
    throw "The feed checkout belongs to $origin, but -Edition $Edition publishes to $expected."
}
if (Test-Path -LiteralPath $StageRoot) { throw "Choose a new stage directory." }
New-Item -ItemType Directory -Path $StageRoot | Out-Null
Push-Location -LiteralPath $PSScriptRoot
try {
    $stage = Join-Path $StageRoot $Edition
    & $Python -c 'from pathlib import Path; import sys; from deployment.release_bundle import stage_release, validate_tree; stage_release(Path(sys.argv[1]), Path(sys.argv[2])); validate_tree(Path(sys.argv[2]), edition=sys.argv[3])' $Build $stage $Edition
    if ($LASTEXITCODE -ne 0) { throw "Stage failed for $Edition" }
    & $Python -m deployment.repository_feed $FeedCheckout $Previous $stage
    if ($LASTEXITCODE -ne 0) { throw "Patch generation failed for $Edition" }
} finally { Pop-Location }
git -C $FeedCheckout add -- manifest.json packages
if ($LASTEXITCODE -ne 0) { throw "Could not stage feed files" }
if ($Publish) {
    git -C $FeedCheckout commit -m "Publish $Edition repository update"
    if ($LASTEXITCODE -ne 0) { throw "Could not commit feed" }
    git -C $FeedCheckout push origin update-feed
    if ($LASTEXITCODE -ne 0) { throw "Could not push feed" }
} else {
    Write-Output "Patches are staged in the feed checkout. Review before committing and pushing."
}

param(
    [Parameter(Mandatory = $true)]
    [string]$Python,
    [Parameter(Mandatory = $true)]
    [string]$AppDirectory
)

$ErrorActionPreference = "Stop"
$directory = Join-Path $AppDirectory "licenses"
New-Item -ItemType Directory -Path $directory -Force | Out-Null
Copy-Item -Path "$PSScriptRoot/licenses/*" -Destination $directory
$pythonLicense = & $Python -c 'from pathlib import Path; import sys; print(Path(sys.base_prefix) / ''LICENSE.txt'')'
if (Test-Path -LiteralPath $pythonLicense) {
    Copy-Item -LiteralPath $pythonLicense -Destination (Join-Path $directory 'Python.txt')
}
$site = & $Python -c 'import sysconfig; print(sysconfig.get_path(''purelib''))'
foreach ($metadata in Get-ChildItem -LiteralPath $site -Directory -Filter '*.dist-info') {
    $files = Get-ChildItem -LiteralPath $metadata.FullName -File |
        Where-Object { $_.Name -match '^(LICENSE|COPYING|NOTICE)' }
    $licenses = Join-Path $metadata.FullName 'licenses'
    if (-not $files -and -not (Test-Path -LiteralPath $licenses)) { continue }
    $target = Join-Path $directory $metadata.BaseName
    New-Item -ItemType Directory -Path $target -Force | Out-Null
    foreach ($file in $files) { Copy-Item -LiteralPath $file.FullName -Destination $target }
    if (Test-Path -LiteralPath $licenses) { Copy-Item -LiteralPath $licenses -Destination $target -Recurse -Force }
}

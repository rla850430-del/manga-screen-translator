param(
    [Parameter(Mandatory = $true)]
    [string]$Python,
    [string]$Destination = "$PSScriptRoot\dist",
    [string]$BuildDirectory = "$PSScriptRoot\build",
    [ValidateSet("standard", "cuda", "rocm")]
    [string]$Edition = "standard"
)

$ErrorActionPreference = "Stop"
$Python = (Resolve-Path -LiteralPath $Python).Path
& $Python -c 'import sys; sys.exit(0 if (3, 12, 1) <= sys.version_info[:3] < (3, 13) else 1)'
if ($LASTEXITCODE -ne 0) { throw "The Windows build requires Python 3.12.1 or newer within 3.12." }
& $Python -c 'import sys, torch; sys.exit(0 if bool(torch.version.cuda) == (sys.argv[1] == ''cuda'') and bool(torch.version.hip) == (sys.argv[1] == ''rocm'') else 1)' $Edition
if ($LASTEXITCODE -ne 0) { throw "Wrong PyTorch variant for -Edition $Edition. Prepare a matching environment with setup.bat." }

$onnxRuntime = & $Python -c 'import onnxruntime as ort; from pathlib import Path; assert ''DmlExecutionProvider'' in ort.get_available_providers(); print(Path(ort.__file__).parent)'
if ($LASTEXITCODE -ne 0) { throw "Install onnxruntime-directml before building." }

# Shared pins are also used by setup-source.py. Prepare baseline OCR files in
# fresh environments so the frozen application can run its stock OCR offline.
Push-Location -LiteralPath $PSScriptRoot
try {
    & $Python -c 'from pathlib import Path; from deployment.build_assets import verify_assets; verify_assets(Path.cwd())'
    if ($LASTEXITCODE -ne 0) { throw "Required build assets are missing or invalid. Run setup.bat first." }
    $modelNames = & $Python -c 'from deployment.build_assets import MODEL_FILES; print(chr(10).join(MODEL_FILES))'
    if ($LASTEXITCODE -ne 0) { throw "Could not read model pins." }
    & $Python -c 'from deployment.build_assets import prepare_stock_ocr_models; prepare_stock_ocr_models()'
    if ($LASTEXITCODE -ne 0) { throw "Could not prepare stock OCR models." }
    $ocrModelNames = & $Python -c 'from deployment.build_assets import STOCK_OCR_MODELS; print(chr(10).join(STOCK_OCR_MODELS))'
    if ($LASTEXITCODE -ne 0) { throw "Could not read stock OCR filenames." }
    $ocrModelSource = & $Python -c 'from pathlib import Path; import rapidocr; print(Path(rapidocr.__file__).resolve().parent / ''models'')'
    if ($LASTEXITCODE -ne 0) { throw "Could not locate stock OCR models." }
}
finally { Pop-Location }
$models = Join-Path $PSScriptRoot 'models'
& "$env:WINDIR/Microsoft.NET/Framework/v4.0.30319/csc.exe" /nologo /platform:x86 "/out:$PSScriptRoot\assets\J2KHost.exe" "$PSScriptRoot\deployment\J2KHost.cs"
if ($LASTEXITCODE -ne 0) { throw "j2k host compilation failed" }
$argsForBuild = @(
    '--add-data', "$PSScriptRoot/assets/J2KHost.exe;assets",
    '--noconfirm', '--windowed', '--onedir', '--noupx',
    '--name', 'MangaScreenTranslator', '--distpath', $Destination,
    '--workpath', $BuildDirectory, '--specpath', $BuildDirectory,
    '--icon', "$PSScriptRoot/assets/app-icon.ico",
    '--add-data', "$PSScriptRoot/assets/app-icon.ico;assets",
    '--add-data', "$PSScriptRoot/third_party;third_party",
    '--add-data', "$PSScriptRoot/llama-engine;llama-engine",
    '--add-data', "$PSScriptRoot/llama-engine-vulkan;llama-engine-vulkan",
    '--add-data', "$PSScriptRoot/embedded-model.json;.",
    '--collect-all', 'rapidocr',
    '--collect-binaries', 'onnxruntime',
    '--collect-binaries', 'ctranslate2',
    '--collect-data', 'manga_ocr',
    '--collect-data', 'unidic_lite',
    '--recursive-copy-metadata', 'manga-ocr',
    '--recursive-copy-metadata', 'rapidocr',
    '--collect-submodules', 'transformers.models.vit',
    '--collect-submodules', 'transformers.models.siglip2',
    '--hidden-import', 'transformers.tokenization_utils_tokenizers',
    '--collect-submodules', 'transformers.models.bert',
    '--collect-submodules', 'transformers.models.vision_encoder_decoder',
    '--hidden-import', 'transformers.models.bert_japanese.tokenization_bert_japanese',
    '--hidden-import', 'fugashi',
    '--hidden-import', 'win32timezone',
    '--hidden-import', 'win32job',
    '--hidden-import', 'onnx.onnx_cpp2py_export',
    '--hidden-import', 'ml_dtypes',
    '--hidden-import', 'truststore',
    '--hidden-import', 'torchvision',
    '--hidden-import', 'shapely',
    '--hidden-import', 'scipy',
    '--hidden-import', 'pyclipper'
)
if ($Edition -eq "rocm") {
    $rocmRoot = & $Python -c 'import torch; from pathlib import Path; print(Path(torch.__file__).resolve().parent.parent)'
    $env:PATH = (Join-Path $rocmRoot '_rocm_sdk_core/bin') + ';' + (Join-Path $rocmRoot '_rocm_sdk_libraries/bin') + ';' + $env:PATH
    if (!(Test-Path "$PSScriptRoot/llama-engine-rocm/llama-server.exe")) { throw "Missing ROCm llama server." }
    $argsForBuild += @('--hidden-import', 'torch._rocm_init', '--collect-all', 'rocm_sdk', '--add-data', "$PSScriptRoot/llama-engine-rocm;llama-engine-rocm")
}
foreach ($name in $ocrModelNames) {
    $file = Join-Path $ocrModelSource $name
    if (Test-Path -LiteralPath $file) {
        $argsForBuild += @('--add-data', "$file;rapidocr/models")
    }
}
& $Python -m PyInstaller @argsForBuild (Join-Path $PSScriptRoot "main.py")
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed ($LASTEXITCODE)" }

$app = Join-Path $Destination 'MangaScreenTranslator'
if ($Edition -eq "rocm") {
    $internal = Join-Path $app '_internal'
    foreach ($dir in @('_rocm_sdk_core', '_rocm_sdk_libraries')) {
        Copy-Item -LiteralPath (Join-Path $rocmRoot $dir) -Destination $internal -Recurse -Force
    }
    Get-ChildItem -LiteralPath $rocmRoot -Directory -Filter 'rocm*.dist-info' | ForEach-Object {
        Copy-Item -LiteralPath $_.FullName -Destination $internal -Recurse -Force
    }
    foreach ($name in @('amdhip64_7.dll','amd_comgr.dll','rocm_kpack.dll')) {
        Copy-Item -LiteralPath (Join-Path $rocmRoot "_rocm_sdk_core/bin/$name") -Destination (Join-Path $internal 'llama-engine-rocm') -Force
    }
    Get-ChildItem -LiteralPath (Join-Path $rocmRoot 'torch/lib') -Directory | ForEach-Object {
        Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $internal 'torch/lib') -Recurse -Force
    }
}

New-Item -ItemType Directory -Path (Join-Path $app '_internal/models') -Force | Out-Null
foreach ($name in $modelNames) {
    Copy-Item -LiteralPath (Join-Path $models $name) -Destination (Join-Path $app '_internal/models')
}
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'README.md'), (Join-Path $PSScriptRoot 'README.en.md'), (Join-Path $PSScriptRoot 'LICENSE'), (Join-Path $PSScriptRoot 'THIRD_PARTY_NOTICES.md') -Destination $app
New-Item -ItemType Directory -Path (Join-Path $app 'docs') -Force | Out-Null
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'docs/USER_GUIDE.md'), (Join-Path $PSScriptRoot 'docs/USER_GUIDE.en.md') -Destination (Join-Path $app 'docs')
if ($Edition -eq "rocm") {
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'docs/AMD_ROCM_TEST.md') -Destination (Join-Path $app 'docs')
}
# Manga OCR opens an example image at startup. Ship a synthetic warm-up image.
$example = Join-Path $app '_internal/manga_ocr/assets/example.jpg'
& $Python -c 'import sys; from PIL import Image, ImageDraw; im = Image.new(''RGB'', (160, 64), ''white''); ImageDraw.Draw(im).text((12, 24), ''OCR warm up'', fill=''black''); im.save(sys.argv[1])' $example
if ($LASTEXITCODE -ne 0) { throw "Could not prepare the OCR warm-up image" }
& (Join-Path $PSScriptRoot "copy-licenses.ps1") -Python $Python -AppDirectory $app

$onnxLicenses = Join-Path $app 'licenses/onnxruntime-directml'
New-Item -ItemType Directory -Path $onnxLicenses -Force | Out-Null
foreach ($name in @('LICENSE', 'ThirdPartyNotices.txt')) {
    Copy-Item -LiteralPath (Join-Path $onnxRuntime $name) -Destination $onnxLicenses
}

foreach ($package in @('torch', 'torchvision')) {
    $packageLicenses = & $Python -c 'import sys; from importlib.metadata import distribution; d=distribution(sys.argv[1]); print(chr(10).join(str(d.locate_file(p)) for p in d.files if p.name in (''LICENSE'',''NOTICE'') and ''.dist-info/'' in str(p)))' $package
    $target = Join-Path $app "licenses/$package"
    New-Item -ItemType Directory -Path $target -Force | Out-Null
    foreach ($license in $packageLicenses) { Copy-Item -LiteralPath $license -Destination $target }
}

# The self-contained updater runs from a temporary location while app files are replaced.
$updaterCache = Join-Path $BuildDirectory 'updater'
& $Python -m PyInstaller --noconfirm --windowed --onefile --noupx --name MangaScreenTranslatorUpdater --distpath $app --workpath $updaterCache --specpath $updaterCache (Join-Path $PSScriptRoot 'deployment/update_helper.py')
if ($LASTEXITCODE -ne 0) { throw "Updater build failed ($LASTEXITCODE)" }
$revisionLine = (Select-String -Path (Join-Path $PSScriptRoot 'app/updates.py') -Pattern '^APP_REVISION = ([0-9]+)$').Matches[0].Groups[1].Value
& $Python -c 'import json,sys; from pathlib import Path; Path(sys.argv[1]).write_text(json.dumps({''revision'':int(sys.argv[2])}), encoding=''utf-8'')' (Join-Path $app '_internal/update-revision.json') $revisionLine
if ($LASTEXITCODE -ne 0) { throw "Could not write update revision" }
$versionLine = (Select-String -Path (Join-Path $PSScriptRoot 'app/updates.py') -Pattern '^APP_VERSION = "([^"]+)"$').Matches[0].Groups[1].Value
& $Python -c 'import json,sys; from pathlib import Path; Path(sys.argv[1]).write_text(json.dumps({''version'':''v''+sys.argv[2],''edition'':sys.argv[3]}), encoding=''utf-8'')' (Join-Path $app 'release-info.json') $versionLine $Edition
if ($LASTEXITCODE -ne 0) { throw "Could not write release metadata" }

if ($Edition -eq "rocm") {
    & $Python (Join-Path $PSScriptRoot "deployment/rocm_bundle.py") $app
    if ($LASTEXITCODE -ne 0) { throw "ROCm bundle optimization failed." }
}

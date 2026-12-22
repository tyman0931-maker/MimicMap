$ErrorActionPreference = "Stop"

$root = $PSScriptRoot
$app = Join-Path $root "mimicmap"
$osf = Join-Path $root "OpenSeeFace"
$build = Join-Path $root "build\standalone"
$workerDist = Join-Path $build "openseeface-dist"
$workerWork = Join-Path $build "openseeface-work"
$workerSpec = Join-Path $build "openseeface-spec"
$workerRuntime = Join-Path $build "OpenSeeFace-runtime"
$buildEnv = Join-Path $root ".venv-build"
$buildPython = Join-Path $buildEnv "Scripts\python.exe"
$osfPython = Join-Path $osf ".venv39\Scripts\python.exe"

if (!(Test-Path -LiteralPath $osfPython)) {
    throw "OpenSeeFace Python 3.9 environment is missing: $osfPython"
}
if (!(Test-Path -LiteralPath (Join-Path $osf "models\lm_model3_opt.onnx"))) {
    throw "OpenSeeFace model files are missing from $osf\models"
}
if (!(Test-Path -LiteralPath $buildPython)) {
    & python -m venv $buildEnv
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to create build environment"
    }
}

& $buildPython -m pip install -r (Join-Path $app "requirements-build.txt")
if ($LASTEXITCODE -ne 0) {
    throw "Failed to install MimicMap build requirements"
}

& $osfPython -m pip install "pyinstaller==6.22.3"
if ($LASTEXITCODE -ne 0) {
    throw "Failed to install OpenSeeFace build requirements"
}

New-Item -ItemType Directory -Force -Path $build, $workerRuntime | Out-Null
Push-Location $osf
try {
    $workerArgs = @(
        "-m", "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--console",
        "--name", "facetracker",
        "--distpath", $workerDist,
        "--workpath", $workerWork,
        "--specpath", $workerSpec,
        "--add-data", "$(Join-Path $osf 'models');models",
        "--add-binary", "$(Join-Path $osf 'dshowcapture\dshowcapture_x64.dll');dshowcapture",
        "--hidden-import", "dshowcapture",
        "facetracker.py"
    )
    & $osfPython @workerArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to build the bundled OpenSeeFace tracker"
    }
}
finally {
    Pop-Location
}

$workerExe = Join-Path $workerDist "facetracker.exe"
if (!(Test-Path -LiteralPath $workerExe)) {
    throw "OpenSeeFace executable was not produced: $workerExe"
}
Copy-Item -LiteralPath $workerExe `
    -Destination (Join-Path $workerRuntime "facetracker.exe") -Force

$dist = Join-Path $root "dist"
$mainWork = Join-Path $build "mimicmap-work"
$mainSpec = Join-Path $build "mimicmap-spec"
New-Item -ItemType Directory -Force -Path $dist | Out-Null

Push-Location $app
try {
    $mainArgs = @(
        "-m", "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--windowed",
        "--name", "MimicMap",
        "--icon", (Join-Path $app "feather.ico"),
        "--distpath", $dist,
        "--workpath", $mainWork,
        "--specpath", $mainSpec,
        "--paths", $app,
        "--add-data", "$(Join-Path $app 'profile.json');mimicmap",
        "--add-data", "$(Join-Path $app 'face_landmarker.task');mimicmap",
        "--add-data", "$(Join-Path $app 'feather.ico');mimicmap",
        "--add-data", "$workerRuntime;OpenSeeFace-runtime",
        "--add-data", "$osf\LICENSE;licenses",
        "--add-data", "$(Join-Path $app 'THIRD_PARTY_NOTICES.txt');licenses",
        "--collect-all", "mediapipe",
        "--collect-all", "numpy",
        "--collect-all", "_sounddevice_data",
        "--collect-all", "pygrabber",
        "--collect-all", "comtypes",
        "--hidden-import", "mimicmap",
        "gui.py"
    )
    & $buildPython @mainArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to build MimicMap.exe"
    }
}
finally {
    Pop-Location
}

$output = Join-Path $dist "MimicMap.exe"
if (!(Test-Path -LiteralPath $output)) {
    throw "MimicMap executable was not produced: $output"
}
Get-Item -LiteralPath $output |
    Select-Object FullName, @{Name = "SizeMB"; Expression = {
        [math]::Round($_.Length / 1MB, 1)
    }}

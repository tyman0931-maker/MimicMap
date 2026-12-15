$ErrorActionPreference = "Stop"

$python = Join-Path $PSScriptRoot "OpenSeeFace\.venv39\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    throw "OpenSeeFace environment not found: $python"
}

& $python -m pip install --force-reinstall --no-deps `
    "numpy==1.21.3" `
    "opencv-python==4.5.5.64" `
    "onnxruntime==1.9.0"
if ($LASTEXITCODE -ne 0) {
    throw "Failed to repair OpenSeeFace dependencies."
}

& $python -c "import numpy, cv2, onnxruntime; print('OpenSeeFace dependencies OK:', numpy.__version__, cv2.__version__, onnxruntime.__version__)"
if ($LASTEXITCODE -ne 0) {
    throw "OpenSeeFace dependency check failed."
}

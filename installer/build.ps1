param(
    [string]$Compiler = 'ISCC.exe',
    [string]$Python
)

$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $buildPython = Join-Path (Get-Location) '.venv-installer\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $buildPython)) {
        if ($Python) {
            & $Python -m venv .venv-installer
        } else {
            py -3.12 -m venv .venv-installer
        }
        if ($LASTEXITCODE -ne 0) { throw 'Could not create the Python 3.12 environment.' }
    }
    & $buildPython -m pip install --disable-pip-version-check -r requirements-installer.txt
    if ($LASTEXITCODE -ne 0) { throw 'Installing build dependencies failed.' }

    $app = (Resolve-Path -LiteralPath 'app.py').Path
    $pythonHome = & $buildPython -c 'import sys; print(sys.base_prefix)'
    if ($LASTEXITCODE -ne 0) { throw 'Could not locate the Python installation.' }
    $pythonLicense = Join-Path $pythonHome 'LICENSE.txt'
    $static = (Resolve-Path -LiteralPath '.venv-installer\Lib\site-packages\streamlit\static').Path

    & $buildPython -m PyInstaller --noconfirm --name Document-QA --specpath build `
        --paths (Get-Location).Path --hidden-import app --add-data "${app}:." `
        --add-data "${pythonLicense}:licenses\Python" --add-data "${static}:streamlit\static" `
        --collect-submodules streamlit `
        --recursive-copy-metadata streamlit --recursive-copy-metadata pypdf `
        --recursive-copy-metadata python-docx --recursive-copy-metadata python-pptx `
        --recursive-copy-metadata requests installer\launch.py
    if ($LASTEXITCODE -ne 0) { throw 'Packaging Document Q&A failed.' }

    & $Compiler 'installer\DocumentQA.iss'
    if ($LASTEXITCODE -ne 0) { throw 'Building the Windows installer failed.' }
}
finally {
    Pop-Location
}

$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
try {
    $reference='build-reference/tiny-dnn'
    $revision='c0f576f5cb7b35893f62127cb7aec18f77a3bcc5'
    if (-not (Test-Path -LiteralPath "$reference/.git")) {
        git clone --no-checkout https://github.com/tiny-dnn/tiny-dnn.git $reference
        if ($LASTEXITCODE -ne 0) { throw 'Reference clone failed' }
    }
    git -C $reference checkout --detach $revision
    if ($LASTEXITCODE -ne 0) { throw 'Pinned reference checkout failed' }
    g++ -std=c++17 -O3 -Isrc/final "-I$reference" "-I$reference/third_party" tests/external_reference.cpp src/final/optimizer.cpp -o build-reference/external_reference.exe
    if ($LASTEXITCODE -ne 0) { throw 'External C++ test compilation failed' }
    $output = & ./build-reference/external_reference.exe
    if ($LASTEXITCODE -ne 0) { throw 'External comparison failed' }
    $output | Set-Content -LiteralPath results/revision/external_reference.txt -Encoding UTF8
    $output
} finally { Pop-Location }

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem

function Invoke-Checked {
    param([string]$Tool, [string[]]$Arguments, [string]$Log)
    # Native tools can emit nonfatal font/cache messages on stderr. Check their
    # exit status instead of turning every stderr line into a PowerShell error.
    $previousPreference = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        $output = & $Tool @Arguments 2>&1
        $exitCode = $LASTEXITCODE
    } finally { $ErrorActionPreference = $previousPreference }
    if ($exitCode -ne 0) { throw "$Tool failed:`n$($output -join "`n")" }
    if ($Log) { $output | Set-Content -LiteralPath $Log -Encoding UTF8 }
    else { $output | ForEach-Object { Write-Host $_ } }
}
function Add-ZipFile {
    param($Archive, [string]$Source, [string]$Entry)
    [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
        $Archive, $Source, $Entry.Replace('\','/'), [System.IO.Compression.CompressionLevel]::Optimal
    ) | Out-Null
}
function New-Archive {
    param([string]$Path)
    if (Test-Path -LiteralPath $Path) { Remove-Item -LiteralPath $Path }
    return [System.IO.Compression.ZipFile]::Open($Path, [System.IO.Compression.ZipArchiveMode]::Create)
}

Push-Location $PSScriptRoot
try {
    $configure = @('-S','.', '-B','build-final', '-DCMAKE_BUILD_TYPE=Release')
    if ($env:OS -eq 'Windows_NT') { $configure += @('-G','MinGW Makefiles') }
    Invoke-Checked -Tool 'cmake' -Arguments $configure
    Invoke-Checked -Tool 'cmake' -Arguments @('--build','build-final')
    Invoke-Checked -Tool 'ctest' -Arguments @('--test-dir','build-final','--output-on-failure')
    Invoke-Checked -Tool (Join-Path $PSScriptRoot 'build-final/analyze_results.exe') -Arguments @()
    Invoke-Checked -Tool (Join-Path $PSScriptRoot 'build-final/AdamRevision.exe') -Arguments @('--analyze')

    $final = Join-Path $PSScriptRoot 'docs/final'
    $qa = Join-Path $final 'qa'
    New-Item -ItemType Directory -Force -Path $qa | Out-Null
    Push-Location $final
    try {
        Invoke-Checked -Tool 'pdflatex' -Arguments @('-interaction=nonstopmode','-halt-on-error','report_final.tex') -Log (Join-Path $qa 'native-build-pass1.txt')
        Invoke-Checked -Tool 'pdflatex' -Arguments @('-interaction=nonstopmode','-halt-on-error','report_final.tex') -Log (Join-Path $qa 'native-build-pass2.txt')
        $logText = Get-Content -LiteralPath report_final.log -Raw
        if ($logText -match 'Overfull|undefined references|Citation .* undefined') { throw 'LaTeX has unresolved layout/reference errors' }
        $info = (& pdfinfo report_final.pdf) -join "`n"
        if ($LASTEXITCODE -ne 0 -or $info -notmatch '(?m)^Pages:\s+(\d+)') { throw 'Cannot inspect PDF' }
        $pages = [int]$Matches[1]
        if ($pages -lt 12 -or $pages -gt 15) { throw "Report has $pages pages; required range is 12-15" }
        Invoke-Checked -Tool 'pdftotext' -Arguments @('report_final.pdf',(Join-Path $qa 'native-report-text.txt'))
        $pdfText = Get-Content -LiteralPath (Join-Path $qa 'native-report-text.txt') -Raw
        if ($pdfText.Contains('??')) { throw 'Unresolved reference in rendered PDF' }
        if ($pdfText -match 'analyze_final\.py|Matplotlib|python analyze') { throw 'Obsolete interpreted analysis workflow in PDF' }
        Invoke-Checked -Tool 'pdftoppm' -Arguments @('-scale-to','1100','-png','report_final.pdf',(Join-Path $qa 'native-final')) -Log (Join-Path $qa 'native-render.txt')
    } finally { Pop-Location }

    $overleaf = New-Archive -Path (Join-Path $final 'overleaf_final.zip')
    try {
        Add-ZipFile $overleaf (Join-Path $final 'report_final.tex') 'report_final.tex'
        Add-ZipFile $overleaf (Join-Path $final 'revision_body.tex') 'revision_body.tex'
        $classPath = (& kpsewhich IEEEtran.cls).Trim()
        if (-not (Test-Path -LiteralPath $classPath)) { throw 'IEEEtran class not found' }
        Add-ZipFile $overleaf $classPath 'IEEEtran.cls'
        foreach ($folder in @('figures','tables')) {
            Get-ChildItem -LiteralPath (Join-Path $final $folder) -File | ForEach-Object {
                Add-ZipFile $overleaf $_.FullName "$folder/$($_.Name)"
            }
        }
        Add-ZipFile $overleaf (Join-Path $final 'README.md') 'README.md'
        Add-ZipFile $overleaf (Join-Path $final 'COMPLIANCE_CHECK.md') 'COMPLIANCE_CHECK.md'
    } finally { $overleaf.Dispose() }

    $source = New-Archive -Path (Join-Path $final 'implementation_cpp.zip')
    try {
        foreach ($name in @('CMakeLists.txt','README.md','build_report.ps1','verify_external_reference.ps1','tests/optimizer_tests_final.cpp','tests/revision_tests.cpp','tests/external_reference.cpp','docs/final/report_final.tex','docs/final/revision_body.tex','docs/final/README.md','docs/final/LANGUAGE_AUDIT.md','docs/final/COMPLIANCE_CHECK.md','docs/final/RESPONSE_TO_REVIEW.md','results/cpp/verification.json','results/cpp/RESULTADOS.md')) {
            Add-ZipFile $source (Join-Path $PSScriptRoot $name) $name
        }
        foreach ($folder in @('src/final','results/cpp','results/c11','results/revision','docs/final/figures','docs/final/tables')) {
            Get-ChildItem -LiteralPath (Join-Path $PSScriptRoot $folder) -File | Where-Object {
                ($folder -ne 'results/cpp' -and $folder -ne 'results/c11') -or $_.Extension -eq '.csv'
            } | ForEach-Object { Add-ZipFile $source $_.FullName "$folder/$($_.Name)" }
        }
    } finally { $source.Dispose() }

    foreach ($name in @('overleaf_final.zip','implementation_cpp.zip')) {
        $archive = [System.IO.Compression.ZipFile]::OpenRead((Join-Path $final $name))
        try {
            $forbidden = @($archive.Entries | Where-Object { $_.FullName -match '\.py[cw]?$|__pycache__' })
            if ($forbidden.Count -ne 0) { throw "Forbidden source in $name" }
        } finally { $archive.Dispose() }
    }
    $validation = [ordered]@{
        report='report_final.pdf'; pages=$pages; format='IEEEtran conference, 10pt, two columns';
        analysis_language='C++17'; statistical_analysis='native C++17'; figure_renderer='native C++ vector PDF';
        python_required=$false; python_files_in_delivery=0; numerical_tests_passed=$true; result_verification_passed=$true;
        optimization_runs=24512; timing_batches=330; historical_optimization_runs=1985;
        vector_figures=@(Get-ChildItem -LiteralPath (Join-Path $final 'figures') -Filter '*.pdf').Count;
        generated_table_files=@(Get-ChildItem -LiteralPath (Join-Path $final 'tables') -Filter '*.tex').Count;
        undefined_references=$false; overfull_boxes=$false; all_pages_rendered=$true;
        pdf_sha256=(Get-FileHash -LiteralPath (Join-Path $final 'report_final.pdf') -Algorithm SHA256).Hash.ToLower();
        github_repository='https://github.com/darioXxx32/Proyect-Adam';
        build_script_publishes_remotely=$false; overleaf_upload_performed=$false; final_recording_provided=$false
    }
    $validation | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $final 'validation.json') -Encoding UTF8
    Write-Host "Verified: $pages IEEE pages; all analysis, statistics and figures in C++17; zero Python files in delivery archives."
} finally { Pop-Location }

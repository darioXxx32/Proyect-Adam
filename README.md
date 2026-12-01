# Adam — Project Presentation II

Final investigation of **Adam (Adaptive Moment Estimation)** for ECMC1018, Analysis of Algorithms, Yachay Tech University.

Repository: [darioXxx32/Proyect-Adam](https://github.com/darioXxx32/Proyect-Adam).

## Final deliverables

- [IEEE report — 15 pages](docs/final/report_final.pdf).
- [Report LaTeX source](docs/final/report_final.tex).
- [Overleaf manuscript workspace](https://www.overleaf.com/project/6b0e20bceca5c157658fcadd/share#8451f1351ae12747b07c78e3b2df4c494c76cf5b3d1864bb).
- [Report source ZIP for Overleaf](docs/final/overleaf_final.zip): choose `report_final.tex`, compiler pdfLaTeX.
- [English main presentation — 14 slides, ten-minute plan](documentacion/presentacion_10min.pdf).
- [Complete presentation — 19 additional Q&A slides](documentacion/presentacion.pdf).
- [English speaker notes](documentacion/notas.pdf).
- [Presentation source ZIP for Overleaf](documentacion/presentacion_final_fuentes.zip): choose `presentacion_10min.tex` for the main talk or `presentacion.tex` for the complete version.
- [Requirement-by-requirement audit](docs/final/COMPLIANCE_CHECK.md).

The report defines Adam formally, derives initialization correction, explains the first-order design paradigm, and analyzes best/average/worst time and space. The final study compares Adam with Momentum, AdaGrad, RMSProp, and AMSGrad using a common maximum tuning budget and separate evaluation starts. It adds conditioning, noise, bias-correction ablation, AdamW/L2, online regret, update-only timing and a tested cosine learning-rate modification.

**All optimization, tuning, numerical verification, statistics, tables and vector figures are native C++17. No Python is required or shipped in the final source archives.** PowerShell orchestrates builds/ZIP creation and LaTeX typesets the documents.

## Build and verify

Run commands from the repository root. On Windows with MinGW:

```powershell
cmake -S . -B build-final -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release
cmake --build build-final
ctest --test-dir build-final --output-on-failure
.\build-final\analyze_results.exe --verify-only
```

On Linux/macOS, omit the generator argument and run `./build-final/analyze_results --verify-only`.

To rerun experiments, execute `AdamAnalysis` from this directory. It writes to `results/cpp/`. Then run `analyze_results` without `--verify-only` to regenerate statistics, tables and figures.

```powershell
.\build-final\AdamAnalysis.exe
.\build-final\analyze_results.exe
```

Re-running timing experiments changes machine-dependent measurements. The narrative timings in the supplied report describe the saved documented run; update them if replacing those measurements.

## What the evidence says

The verifier checks **1,985 optimization runs and 175 timing batches**, plus baseline traces, regularization and the periodic sequence. Tuning uses seven rates and four starts per configuration; evaluation uses twenty different starts.

Adam reaches the gradient criterion in all twenty deterministic Rastrigin starts but reaches the global-value threshold in none. Cosine scheduling lowers median loss on both noisy quadratics but substantially worsens mean and maximum losses. The report preserves this adverse evidence and does not claim universal superiority, convergence or robust improvement.

The experiments use analytic objectives and synthetic noise. Regression and neural-network training are application examples, not measured dataset results.

## Rebuild the documents without Python

```powershell
powershell -ExecutionPolicy Bypass -File .\build_report.ps1
powershell -ExecutionPolicy Bypass -File .\documentacion\compilar.ps1
```

The report requires IEEEtran and the slides use Beamer; use pdfLaTeX. Each Overleaf ZIP contains its local figures and tables. The presentation entry point includes `adam_main.tex` and `adam_backup.tex`, which must stay in the project.

## Source and data map

| Location | Purpose |
|---|---|
| `src/final/` | Current C++17 optimizers, objectives, runner, analyzer, statistics and PDF renderer |
| `tests/optimizer_tests_final.cpp` | Mathematical and state-contract checks |
| `results/cpp/` | Final saved results and verification metadata |
| `results/c11/` | Optional numerical-reference CSVs |
| `docs/final/` | Report, sources, native figures/tables and Overleaf/source archives |
| `documentacion/` | English Adam-first presentation, Q&A, notes and source archive |

Earlier C++/C11 implementations are optional reference targets (`BUILD_LEGACY_CPP` and `BUILD_C11_REFERENCE`); the default build is the final native C++ implementation. Historical course materials are not required for the final workflow.

## Submission status

The local deliverables and their checks are recorded in the audit. GitHub's final destination is this repository. The Overleaf ZIP must still be uploaded to the manuscript workspace; a prepared ZIP does not mean an Overleaf update has occurred.

The user confirmed an in-class presentation. The supplied course instructions separately mention a recording, but no direct final-recording URL was provided. The report retains the existing folder with an explicit status note. Moodle upload, oral delivery, recording if required by the instructor, and the deadline from the official class schedule remain student actions.

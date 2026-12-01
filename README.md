# Understanding Adam — revised controlled investigation

Native C++17 experiments, mathematical analysis and a 12–15-page IEEE Conference report. Repository: https://github.com/darioXxx32/Proyect-Adam.

## Deliverables

- [Revised IEEE report](docs/final/report_final.pdf) and [LaTeX entry point](docs/final/report_final.tex).
- [Overleaf source ZIP](docs/final/overleaf_final.zip): main file `report_final.tex`; includes `revision_body.tex`, IEEEtran, figures and tables.
- [C++ implementation and reproducibility ZIP](docs/final/implementation_cpp.zip).
- [English ten-minute talk](documentacion/presentacion_10min.pdf), [complete deck](documentacion/presentacion.pdf), [speaker notes](documentacion/notas.pdf), and [slide source ZIP](documentacion/presentacion_final_fuentes.zip).
- [Response to scientific review](docs/final/RESPONSE_TO_REVIEW.md) and [requirements audit](docs/final/COMPLIANCE_CHECK.md).
- [Overleaf workspace](https://www.overleaf.com/project/6b0e358174aceaa60f4acd9f/share#88798fd491e8f4ee8afaa3ebbf44a7cc6f971f62ddbb84f1).

## What changed after review

The old four-point tuning design was almost collinear. The revision uses mt19937 and randomized Latin hypercubes: 24 tuning / 64 held-out starts, with 8 independent evaluation replicates. The primary grid has 11 rates and now includes plain SGD. Further experiments vary betas, noise, dimension, condition and structured rotations. There are 24,512 optimization executions and 330 randomized timing batches; these are work counts, not independent statistical samples.

The central conclusion changed: nominal-rate cosine reproduces severe tails, but a low-exposure constant arm also has tails. Equal-exposure and independently tuned cosine remove that deterioration on the tested noisy quadratics. Equal-exposure cosine wins 61/64 pairs per objective; the conservative cluster sign test with ten-comparison Holm adjustment gives p=0.078125. No significance at 5%, universal ranking or new optimizer is claimed.

All numerical experiments, sampling, statistics, verification, tables and vector-PDF figures are **C++17**. No Python is required or included in delivery archives. PowerShell orchestrates builds and packaging; LaTeX typesets documents.

## Build and reproduce

From the repository root, with MinGW on Windows:

```powershell
cmake -S . -B build-final -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release
cmake --build build-final
ctest --test-dir build-final --output-on-failure
.\build-final\AdamRevision.exe --verify-only
```

Saved CSVs are supplied. To regenerate the revised experiment, then regenerate tables and figures:

```powershell
.\build-final\AdamRevision.exe --run
.\build-final\AdamRevision.exe --analyze
.\build-final\AdamRevision.exe --replay
```

`--run` replaces revised optimization and timing data. Machine-dependent timing will change. `--replay` checks selected saved endpoints by reexecuting them; it is author-side reproduction, not third-party certification. On Linux/macOS omit the generator, omit `.exe`, and use `./build-final/AdamRevision`.

`results/revision/` is the current evidence. `results/cpp/` and `docs/archive/report_before_peer_review.pdf` preserve the historical study; `AdamAnalysis` and `analyze_results` reproduce that older protocol. Do not merge its samples into revised inferential statistics.

An optional actual third-party C++ comparison is available:

```powershell
powershell -ExecutionPolicy Bypass -File verify_external_reference.ps1
```

It uses a pinned tiny-dnn revision, checks AdaGrad parity and audits Adam's different epsilon convention. It does not assert that the two Adam formulas are identical.

## Documents and provenance

```powershell
powershell -ExecutionPolicy Bypass -File build_report.ps1
Copy-Item docs/final/figures/*.pdf documentacion/figuras/ -Force
Copy-Item docs/final/tables/revision_*.tex documentacion/tablas/ -Force
powershell -ExecutionPolicy Bypass -File documentacion/compilar.ps1
```

The report build uses existing CSVs, runs native checks, compiles and renders the report, and refreshes ZIPs. It does not implicitly rerun all experiments or upload to Overleaf/Moodle. See `results/revision/ARTIFACT.md` for source version and checksums. No archival DOI, third-party reproduction or author-selected code license is invented. Analytic objectives isolate mechanisms; real-data learning and generalization remain outside the measured scope.

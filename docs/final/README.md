# Revised manuscript

`report_final.pdf` is the English IEEE Conference report. `report_final.tex` is its entry point and includes `revision_body.tex`. The final build verifies the required 12–15 pages, references, overflow warnings, rendered pages and source archives.

Current experiment: `results/revision/`, generated and analyzed by `AdamRevision` in native C++17. Historical mechanism probes are explicitly identified and remain in `results/cpp/`. See `RESPONSE_TO_REVIEW.md` for the scientific corrections and remaining limitations.

Upload `overleaf_final.zip` to Overleaf and select **report_final.tex**, pdfLaTeX. Both source files, IEEEtran.cls, generated tables and vector-PDF figures are included. The source contains the user-supplied Overleaf and GitHub links. The build does not upload to the live editing project.

`implementation_cpp.zip` contains native source, tests, CSVs, metadata and reproduction instructions. All experiments, statistical analysis and figures use C++17; there is no Python in either delivery archive. PowerShell only orchestrates compilation and ZIP creation.

Build from the repository root with `powershell -ExecutionPolicy Bypass -File build_report.ps1`. It analyzes saved data rather than rerunning optimization. To regenerate the experiment first, run `AdamRevision --run`, then `AdamRevision --analyze`. Timing outputs are machine dependent.

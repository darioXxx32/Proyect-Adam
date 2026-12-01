# Source review and English narrative revision

The presentation uses `docs/final/report_final.tex`, its 15-page PDF, the current C++17 implementation in `src/final/`, and the saved evidence in `results/cpp/`. The earlier review inventoried 195 project artifacts in `revision_archivos.csv`; that inventory identifies the earlier review snapshot, not every later documentation edit.

## What changed in this revision

The previous deck began with the investigation and moved quickly to comparisons. The revised English deck teaches Adam first: optimization, coordinate scaling, first moment, second moment, initialization correction, one worked numerical update, the complete algorithm, and its implementation. Only then does it introduce experiments and alternative methods. The main talk grows from 13 to 14 slides while retaining a 600-second plan. All 19 backup slides and all speaker notes are in English.

The source is separated into a stable entry point (`presentacion.tex`), the main narrative (`adam_main.tex`) and backup material (`adam_backup.tex`). The build script checks the new 14/33/33 page counts and updated timings. The previous Spanish source is retained only as an ignored QA snapshot, outside the source delivery archive.

## Evidence boundaries retained

- The algorithm uses epsilon outside the root, increments the counter before correction and checks dimensions and finite values.
- Adam's raw second moment is not a centered variance or a full Hessian.
- The initialization expectation argument assumes stationary moments; it is not a convergence proof.
- The worked example uses `theta^2` throughout: gradient 4 at theta 2, raw moments 0.4 and 0.016. It does not silently switch to `theta^2/2`.
- Stationarity, global-value tolerance, online regret and runtime are separate metrics.
- The study adjusts seven rates on four starts and evaluates on twenty other starts; actual work can differ under early stopping.
- AMSGrad's uncorrected-moment formulation and RMSProp's different beta2 are explicit in backup material.
- The schedule improves median loss but substantially worsens mean and maximum losses. Its adverse evidence remains visible in the main talk.
- All saved numerical analysis and figures come from C++17. No Python script was executed or added for this presentation.
- Application examples are not presented as measured neural-network training or external-dataset experiments.

## Current versus historical sources

Current sources: CMakeLists, README, native optimizer/objective/runner/analyzer/renderer/statistics code, final C++ tests, final report, generated tables and vector figures, and result CSV/verification metadata.

Historical sources: Presentation I code and standalone experiments, original plots and CSVs, preliminary report and slides, the C11 reference, proposal PDFs, legacy scripts and LaTeX build products. These explain the project's evolution but are not substituted for the final evaluation results.

The research results were not regenerated or retuned for the English deck. The saved timing observations remain those of the report's documented run. The presentation explains Adam and its limits rather than claiming that all objectives were solved globally.

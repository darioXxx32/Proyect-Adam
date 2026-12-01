# English presentation after scientific review

Main entry point: `presentacion_10min.tex` (14 slides, ten-minute rehearsal plan). `presentacion.tex` adds 19 optional Q&A slides; `notas.tex` produces 33 English speaker-note pages.

The first eight slides explain Adam progressively: objective, gradient, coordinate scales, first moment, raw second moment, initialization correction, complete update and native C++ complexity. `adam_research.tex` contains the final six research slides. `adam_backup.tex` supplies the detailed definitions, protocol, controls, uncertainty and limitations.

Revised numerical evidence comes from `results/revision/`, generated in C++17. Historical periodic-gradient and zero-data-gradient regularization probes are identified explicitly. Figures and tables are unchanged copies of native outputs from `docs/final/`.

The scientific revision corrects a biased tuning sampler, expands rates and starts, adds SGD and geometry/noise/coefficient sensitivity, and tests five schedule arms. Equal-exposure and independently tuned cosine remove the extreme tails observed in the nominal-rate comparison on the sampled quadratics. A large descriptive paired improvement is reported with conservative adjusted p=0.078125, without claiming 5% significance.

Compile with `powershell -ExecutionPolicy Bypass -File compilar.ps1`. Copy current native figures and revision tables from `docs/final/` first, as described in the root README. The source archive is self-contained for Overleaf; choose `presentacion_10min.tex` or `presentacion.tex` as the main file. The script checks page counts, overflow/link warnings, planned duration and figure provenance. No Python is required.

## Bilingual speaking guide

[guia_bilingue_14_slides.pdf](guia_bilingue_14_slides.pdf) contains one page per main slide: an English speaking script, Spanish explanation, pointers, timing, cautions and transitions. Its editable source is [guia_bilingue_14_slides.tex](guia_bilingue_14_slides.tex). Compile it separately with pdfLaTeX; present only the English script in class.

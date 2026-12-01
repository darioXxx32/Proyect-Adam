# Language and pipeline audit

All current optimization, sampling, tuning, sensitivity experiments, descriptive and inferential statistics, result verification and scientific vector-PDF rendering use native C++17. Sources: src/final/optimizer.*, objectives.*, revision.cpp, revision_support.hpp, statistics.hpp, figure.*, plus tests/.

PowerShell invokes compilers, records hardware metadata, copies artifacts and creates ZIPs. LaTeX typesets the report and slides. No Python is executed or required. Both report delivery archives are scanned for .py/.pyc/.pyw files by build_report.ps1. The presentation archive is scanned by documentacion/compilar.ps1.

Historical local coursework may include old interpreted scripts, but these are not part of the final reproducible pipeline or published source delivery. Historical C11/C++ results are kept separate from the revised C++17 experiment.

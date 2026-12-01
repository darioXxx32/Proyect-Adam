# Fixed numerical artifact

Numerical source and saved data commit: **473d76a85fd3e6469a973cf75dbce3ee2f0af201**.

Final report/slide delivery tag: **v2.0-exposure-review** in https://github.com/darioXxx32/Proyect-Adam.

The code/data commit precedes document packaging so its identity can be embedded in the manuscript without circular self-hashing. The final delivery tag adds the revised report, slides, archives and provenance documentation. A Git tag is versioned provenance, not an archival DOI. No license choice or third-party reproduction is asserted.

`checksums.csv` gives SHA-256 for every numerical artifact (excluding this document and the checksum file). There are 24,512 optimization rows, 330 timing batches, eight independent primary evaluation replicates per setting, and 138 successfully replayed selected endpoints. Five automated CTest groups pass on the documented compiler.

Build from the source commit or delivery tag; run AdamRevision --verify-only to validate saved results and --replay to reexecute selected endpoints. AdamRevision --run regenerates the complete design; timing will change. AdamRevision --analyze produces tables, statistics and vector-PDF figures. Compiler/platform changes can alter rounding and near-tied tuning choices; no universal bitwise reproducibility is promised.

The optional external test uses tiny-dnn commit c0f576f5cb7b35893f62127cb7aec18f77a3bcc5. Its unmodified optimizer header is downloaded by verify_external_reference.ps1, not redistributed as project-owned code. AdaGrad parity and Adam epsilon-convention differences are documented in external_reference.txt. All executable analysis is C++17.

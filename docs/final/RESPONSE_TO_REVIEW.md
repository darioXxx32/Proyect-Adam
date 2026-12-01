# Response to scientific review — 30 November 2026

The review was applied as a substantive revision of the implementation, experimental design, analysis and manuscript. The study remains a controlled investigation of Adam; no claim of publication acceptance, new optimizer, or established general novelty is made.

The central conclusion changed. At the original nominal initial rate, cosine again has small medians and extreme tails. A lower-exposure constant arm also has extreme tails. Matching cumulative rates or independently tuning cosine removes that observed deterioration in the two sampled noisy quadratics. The revised title therefore emphasizes **exposure-controlled experiments**, rather than asserting an intrinsic failure of cosine.

## Response to the 26 requested corrections

| # | Requested correction | Status and evidence |
|---|---|---|
| 1 | Define an original scientific contribution | **Partial.** Focused, falsifiable confound analysis; literature positioning and explicit novelty limits. General originality is not established. |
| 2 | Correct initial-point generation | **Done.** `revision_support.hpp`: mt19937, randomized LHS, independent replicate streams. Original correlation 1 reproduced in `sampling_audit.txt`. |
| 3 | Retune on representative starts | **Done.** 24 tuning / 64 held-out starts, 11-rate primary grid extending to 2. Complete candidate matrix in `runs.csv`; selection recomputed by analyzer. Boundary optima remain flagged. |
| 4 | Add Related Work | **Done.** Dedicated manuscript section; Choi, Sivaprasad, Schmidt, AlgoPerf and Attia–Koren, in addition to original method papers. Primary sources checked. |
| 5 | Equalize cumulative learning rates | **Done.** Five arms; exposure 10 versus 5.05 controlled in both directions. Analyzer verifies the discrete sums numerically. Actual path lengths also saved. |
| 6 | Tune cosine independently | **Done.** Same 11 candidates and 24 tuning instances; selected rate 0.001 on both primary noisy objectives. |
| 7 | Statistics and effect sizes | **Done with limits.** Cluster-bootstrap median and paired-log-ratio intervals, exact two-sided sign tests on 8 independent replicate medians, 10-contrast Holm family, point-level wins, p90/p95. Conditional on one tuning design; no 5% significance claim. |
| 8 | Investigate extreme cosine losses | **Done within controlled scope.** Low constant exposure also produces severe tails; equal-exposure and separately tuned cosine eliminate them on evaluated instances. No universal causal claim. |
| 9 | Higher-dimensional optimization | **Done.** Quality evaluation at d=10,100,1000, distinct from update timing through 10000. |
| 10 | Multiple condition numbers | **Done.** Geometry suite kappa=1,100,10000. |
| 11 | Rotated quadratics | **Done with scope limit.** Two seeded Householder reflections per dimension; eigen-coordinate-matched starts. One structured rotation per dimension, not a Haar-random rotation study. |
| 12 | Multiple noise levels | **Done.** Primary 0/.1, additional full-budget .01/1; geometry 0/.1. Uniform bounded noise explicitly distinguished from real minibatch noise. |
| 13 | Plain SGD baseline | **Done.** Native optimizer branch, first-step tests, full primary tuning/evaluation and geometry/timing comparisons. |
| 14 | Learning task or justify exclusion | **Done by explicit scope justification.** Known analytic objectives isolate the confound. No real dataset or learning/generalization result is claimed. External validity remains limited. |
| 15 | External implementation reference | **Partial but executed.** Actual pinned tiny-dnn C++ header: AdaGrad parity; Adam convention audit plus independent long-double recurrence. Epsilon placement differs, so no false claim of identical Adam variants. All methods are not externally certified. |
| 16 | Explain RMSProp oscillation | **Done.** Derived amplitude (alpha-epsilon)/2; 500-step final-window coordinate diagnostics in 2D/10D; magnitude and alternating signs inspected. Not a global attraction theorem. |
| 17 | Complete formulas/hyperparameters | **Done.** Explicit RMSProp equations, SGD, method conventions, consolidated coefficients and experimental rate grids. Total complexity includes F(d) and G(d). |
| 18 | Average-regret figure | **Done.** Late-region zoom with readable difference; original full CSV preserved. |
| 19 | Paired comparison figure | **Done.** Unconnected paired log-loss scatter; square/cross markers; IDs never presented as trajectories. |
| 20 | Numerical precision | **Done for revised evidence.** Generated five-significant-digit tables and explicit historical half-update medians 1520.5 and 8627.5. Raw CSVs retain 17 digits. |
| 21 | Timing dispersion | **Done.** 11 randomized batches per method/dimension; median and q25/q75; 330 batches total. Shared-machine interference remains possible. |
| 22 | Hardware specification | **Done.** CPU, cores/threads, RAM, Windows version, GCC and flags in hardware.json and manuscript. |
| 23 | Expand bibliography | **Done.** 13 primary/source references, including recent annealing/tuning work. Literature search does not certify exhaustive novelty. |
| 24 | Publish fixed reproducible version | **Versioned Git publication.** Code/data commit and final tag recorded in `results/revision/ARTIFACT.md`. A Git tag is not a DOI or third-party archival certification. |
| 25 | Remove course-specific article wording | **Done in manuscript.** Author affiliation retained; course identifiers removed from title block, abstract and narrative. The course-required Overleaf link remains in the resources annex. |
| 26 | Adapt to selected journal/conference | **Pending a named venue.** IEEE Conference format and 12–15-page course constraint retained. No fictitious venue or acceptance criteria supplied. |

## Evidence and independent units

There are **24,512 revised optimization executions** and **330 timing batches**. These are work counts, not independent sample counts. Primary held-out inference uses 8 independent LHS replicates, each containing 8 paired start/noise instances. Functions are analyzed separately. The 10 contrasts include four arms versus full-rate constant plus a direct lower-exposure shape contrast on each noisy objective.

Equal-exposure cosine wins 61/64 pairs per objective, with unadjusted cluster sign p=0.0078125 and Holm-adjusted p=0.078125. The conclusion does not claim 5% significance. Bootstrap intervals are pointwise and conditional on completed tuning.

The historical report is retained in `docs/archive/report_before_peer_review.pdf`; its 1,985-run results stay in `results/cpp/`. They are not merged into revised statistical samples. The English slides and speaker notes are synchronized with the new conclusions.

## Remaining publication work

General novelty, a named venue's editorial requirements, third-party reproduction, an archival DOI and an author-selected code license remain unresolved. This revision does not fabricate these. A real learning benchmark would broaden validity but was excluded here to preserve a focused controlled study. A public editing link is retained because the course deliverable explicitly requests it; a research submission could replace it with a suitable source archive.

# Understanding Adam — final presentation

An English presentation built around learning Adam step by step. The first 5 minutes 30 seconds explain the optimization task, the motivation for adaptive scaling, both moments, bias correction, the full update, and its C++ implementation. The experimental study follows that foundation. Comparison methods are supporting evidence, not the main subject.

## Open these files

- **`presentacion_10min.pdf`**: 14 main slides, with a ten-minute rehearsal plan.
- **`presentacion.pdf`**: those 14 slides plus 19 optional backups for the five-minute Q&A.
- **`notas.pdf`**: English speaker notes for every slide, including transitions, numerical explanations and limits of each claim.
- **`presentacion.tex`**: the main LaTeX entry point.
- **`adam_main.tex`**: the main Adam-first narrative and its speaker notes.
- **`adam_backup.tex`**: derivations, detailed comparisons and Q&A notes.
- `presentacion_final_fuentes.zip`: a self-contained source package for local compilation or Overleaf.

All experimental numbers remain the report's verified C++17 results. The figures are unmodified native C++ vector PDFs copied from `docs/final/figures/`. No Python is required.

## Step-by-step narrative and rehearsal plan

| Slide | Question being answered | Duration | End time |
|---|---|---:|---:|
| 1 | What is Adam, and what do we want to understand? | 0:20 | 0:20 |
| 2 | What is the optimization task and a gradient update? | 0:35 | 0:55 |
| 3 | Why adapt the scale of individual coordinates? | 0:45 | 1:40 |
| 4 | What does the first moment remember? | 0:40 | 2:20 |
| 5 | What does the second moment estimate? | 0:40 | 3:00 |
| 6 | Why correct zero initialization? A worked update. | 0:50 | 3:50 |
| 7 | How do the pieces form the complete Adam algorithm? | 0:45 | 4:35 |
| 8 | How is it implemented, and what does a step cost? | 0:55 | 5:30 |
| 9 | How did we investigate Adam fairly? | 0:45 | 6:15 |
| 10 | What did Adam achieve on our benchmark functions? | 0:55 | 7:10 |
| 11 | What does the periodic-gradient experiment reveal? | 0:35 | 7:45 |
| 12 | Did changing Adam's learning rate improve it? | 1:00 | 8:45 |
| 13 | How does AdamW change Adam's regularization? | 0:35 | 9:20 |
| 14 | What can we now explain and defend about Adam? | 0:40 | 10:00 |

These are planned rehearsal timings, not a measured recording. Practice aloud; the notes explain more than must be read word for word. The opening now spells out **Adaptive Moment Estimation** and introduces notation before presenting the full recurrence.

## The worked example

The same example is used across the explanation: `f(theta)=theta^2`, `theta0=2`, `g1=4`, rate `0.1`. Plain gradient descent reaches `1.6`. Adam has raw moments `0.4` and `0.016`; after correction they are `4` and `16`, producing a first parameter near `1.9`. This is algebra illustrating an update, not an additional benchmark claim or evidence that Adam is faster.

The two-coordinate first-step example also assumes zero initial moments and negligible epsilon. Its normalization is not presented as a universal guarantee or a statement about all later steps.

## Compile without Python

From this directory:

```powershell
powershell -ExecutionPolicy Bypass -File .\compilar.ps1
```

Or compile each entry point twice using pdfLaTeX:

```powershell
pdflatex -interaction=nonstopmode -halt-on-error presentacion.tex
pdflatex -interaction=nonstopmode -halt-on-error presentacion.tex
pdflatex -interaction=nonstopmode -halt-on-error presentacion_10min.tex
pdflatex -interaction=nonstopmode -halt-on-error presentacion_10min.tex
pdflatex -interaction=nonstopmode -halt-on-error notas.tex
pdflatex -interaction=nonstopmode -halt-on-error notas.tex
```

The build script clears generated auxiliary files, checks page counts, timing totals, overflow warnings, links and figure provenance, then rebuilds the source ZIP. It does not calculate experimental statistics.

In Overleaf, choose `presentacion.tex` for the complete deck, `presentacion_10min.tex` for the main talk, or `notas.tex` for speaker notes. Use pdfLaTeX. Keep both `adam_main.tex` and `adam_backup.tex` in the uploaded package.

## What the backup covers

Bias-correction derivation, first-step scaling, comparator conventions, objective gradients, Momentum stability, full-run complexity, Rosenbrock comparisons, chosen rates, the correction ablation, AdamW/L2, online regret, cosine scheduling, adverse tails, run counts, timing, limitations, requirement mapping and sources.

The talk retains the important negative evidence: Adam's Rastrigin stationarity does not imply global success, and cosine scheduling improves the median while worsening means and maxima. No neural-network benchmark, universal convergence guarantee, or robust schedule improvement is claimed.

The final source repository is https://github.com/darioXxx32/Proyect-Adam. The Overleaf and recording-folder links are established project destinations; they do not certify an updated manuscript or a new recording. The user confirmed an in-class presentation. The official course schedule must supply the submission deadline.

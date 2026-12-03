# QA_REPORT.md: the Step 9 gate, with evidence (Nov 22, 2026)

The gate was run by the orchestrator, so it is not independent. The independent checks are the two read-only red-team passes (`reviews/redteam_final.md`).

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | The chosen project meets Topic 1 (basic) as written | PASS | CycleGAN written and trained by me; the same transfer with diffusion (SDEdit loop written by me); comparison on style quality, content preservation and coherence; failure cases. Requirements mapping in `GOAL.md`; the reviewer checked it against `Final_project.pdf` and raised no gap. |
| 2 | Notebook restarts and runs end to end; QUICK_RUN works; every code cell has a plain-English note | PASS | Full run from a fresh kernel (`jupyter nbconvert --execute`): 92 cells, 44 code cells, 0 error outputs, every code cell has a markdown note of 40 or more characters directly above it (checked by script). QUICK_RUN passed earlier (`logs/nbconvert_quick.log`). Four markdown notes were corrected after the run (negative prompt, ladder prompt); code cells are unchanged. |
| 3 | Every number, table and figure in report and slides matches a file in `results/` | PASS, with the listed exceptions | `scripts/make_report_numbers.py` writes every measured number (`report/generated/numbers.json`, 916 values); the PDF has no `??`; `scripts/check_numbers.py` reports no unexplained number in the report text or the slides (`slides/slide_numbers_check.txt`). Typed in the text on purpose: settings (learning rate, tolerance 0.05, 10,000 resamples, snapshot steps, strengths 0.5/0.6/...) and the neutral-prompt strength. Figures are the files in `results/figures/`. The reviewer rechecked the report numbers against the source files. |
| 4 | `report.pdf` compiles, is brief, has no placeholders, covers failure cases | PASS | `report/report.pdf` (same file as `main.pdf`): 6 pages, no TODO or `??`; failure cases in Section 6 with hypotheses labelled; limitations and an AI-use disclosure included. |
| 5 | The `.pptx` has the five required parts, fits 20 minutes, has speaker notes | PASS | 15 slides: overview 1 to 3, methodology 4 to 7, experiments 8, results 9 to 14, personal takeaways 15 (marked DRAFT). Notes on all 15 slides, about 1,980 words (about 15 minutes of speaking plus time on figures). Rendered with PowerPoint and checked visually. |
| 6 | The study kit matches the actual code | PASS after fixes | The first review found 7 mismatches (dataset size, PSNR, start timestep, prompt rule, file name, seed spread, H2 wording); all corrected. The second pass is recorded in `reviews/redteam_final.md`. |
| 7 | Nothing was written into the Project 3 folder (`completed/`) | PASS | A scan of every tool call of the session found no write, edit or command targeting `completed/`; only reads. Its files are dated before the work started. |
| 8 | The archive opens and holds everything listed; `MANIFEST.md` and `cleanup.sh` exist | see the packaging output below | `final_project_submission.zip` built by `scripts/package.py`; opened and listed to check. `cleanup.sh` exists and was NOT run. |

## Things that are not verified or not done
- The strength-0 H2 control (does the VAE or the resize lower H2?) was not run, so that explanation is a hypothesis.
- KID has no error bars.
- The takeaways slide is a draft for the student to rewrite.
- GAN: one seed per style.
- The notebook was executed on the hub; the hub web login expired during the run (training was not affected), so some files were copied to the laptop through the terminal with sizes checked; the executed notebook on the laptop has four corrected markdown notes that the hub copy does not.

## Packaging result (item 8)
`final_project_submission.zip` (about 101 MB, 170 files) was built by `scripts/package.py` and tested: the archive opens, `testzip` reports no error, and it contains the executed notebook (92 cells, 0 errors), `report/report.pdf` and the LaTeX sources, `slides/final_slides.pptx`, the six study-kit files plus `failure_notes.md`, `results/`, `src/`, `scripts/`, `notebook_src/`, `weights/` (two generators), the documents, `QA_REPORT.md`, `MANIFEST.md` and `cleanup.sh`. Left out on purpose: virtual environment, caches, datasets, other checkpoints, per-image output PNGs. `MANIFEST.md` lists everything created on the server with sizes. `cleanup.sh` was not run.

## Second red-team pass
No blocking finding remains; the five important findings of the second pass were fixed (see `reviews/redteam_final.md`). That pass was not repeated after those last wording fixes, so the final wording has been checked by me only (numbers by `scripts/check_numbers.py`, layout by recompiling and re-rendering).

## Nov 24 pass: line-by-line wording check
Done by the orchestrator (not independent).
- Checked every claim in the report and slide notes that compares methods against `report/generated/numbers.json`. Found and fixed: "the GAN is ahead at every strength" is true for S1 and S2 only, and for Ukiyo-e S2 at strength 0.8 (0.930 against 0.915) the gap is smaller than the seed noise (mean 0.067), so the abstract, results, qualitative paragraph, conclusion, slides 9, 11 and 15 and `qa_prep.md` now say so; the Content bullet of the conclusion ("at any comparable stylisation") now names the painting probability; "changes little after 20,000 steps" became "fluctuates around the same level" (Van Gogh S1 0.380, 0.345, 0.381); a stray capital letter in the slide 7 notes.
- The report was 7 pages after the additions and was trimmed back to 6 (margin 0.8 in, two figures slightly smaller, a few sentences shortened). `scripts/check_numbers.py` reports no unexplained number; the PDF has no `??`.
- Still true: the final wording has not been read by an independent reviewer; "to my eye" statements are readings of the figures that the student must confirm by looking at them.

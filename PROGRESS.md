# PROGRESS.md

Updated after every step. Times are Indy time (EST). Hub project root: `~/final/final_project/`.

| When | Step | Status | Evidence |
|---|---|---|---|
| Nov 22 | Read course PDF, assignment, Project 3 documents | done | GOAL.md |
| Nov 22 | Cloud GPU proof (host `ml.luddy.indianapolis.iu.edu`, A16 GPUs 0 to 23 usable) | done | `logs/gpu_proof.txt` |
| Nov 22 | Environment (venv, torch 2.11.0+cu128, diffusers 0.43.0, transformers 5.24.0) and downloads (two datasets, SD 1.5 fp16, CLIP, VGG-19) | done | `results/env_freeze.txt`, `logs/setup.log` |
| Nov 22 | Topic choice (14 candidates scored, C01 chosen), red-team review, plan approved with changes | done | DECISIONS.md, `reviews/redteam_topics_plan.md`, PLAN.md, PROTOCOL.md |
| Nov 22 | CycleGAN code and 300-step smoke test (about 0.3 s per step on an A16) | done | `logs/smoke_gan.log` |
| Nov 22 | Full CycleGAN training started for both styles, 80,000 steps each (about 6.5 hours), detached on GPUs 0 and 3 | done (80,000 steps) | `logs/gan_vangogh_full.log`, `logs/gan_ukiyoe_full.log` |
| Nov 22 | SDEdit code and smoke test (strength 0.5: 6.3 s, strength 0.8: 9.7 s per image, 2.8 GB peak) | done | `logs/smoke_sdedit.log`, `logs/smoke_strip.png` |
| Nov 22 | Notebook sections 1 to 10 written (`notebook_src/`), QUICK_RUN end-to-end test | done | `logs/nbconvert_quick.log` |
| Nov 22 | Full run finished: diffusion sweeps (1,280 images), both CycleGANs (80,000 steps, about 6.4 h each), evaluation, figures; executed notebook has 92 cells, 0 errors | done | `final_project.ipynb`, `results/headline.json`, `logs/` |
| Nov 22 | Results pulled to the laptop (checksum verified), report numbers generated, report written (6 pages) and compiled | done | `report/report.pdf`, `report/generated/numbers.json` |
| Nov 22 | Humanizer pass on report prose | done | `report/humanizer_check.txt` |
| Nov 22 | Slides built (15, speaker notes on all), study kit results filled in | done | `slides/final_slides.pptx`, `study/` |
| Nov 22 | Red-team review of report, slides and study kit | see `reviews/redteam_final.md` | |
| Nov 22 | QA gate, packaging | see `QA_REPORT.md` | |

Note on the hub web login: the university single sign-on session expired during the long run, so the file API of the Jupyter page stopped working. Training was not affected. Results were copied from the server through the terminal connection (base64 in chunks, size checked against the source file) instead.

## Follow-up (Nov 28, 2026)

| When | Step | Status | Evidence |
|---|---|---|---|
| Nov 28 | Originals snapshotted (SHA-256), `AGENTS_FOLLOWUP.md` written | done | `scratch/originals_sha256.txt` |
| Nov 28 | Job 1: work-package audit, `contributions_input.csv`, `CONTRIBUTIONS.md`, `reflection_questions.md`, `report_v2/` (6 pages), `slides_v2/` (15 slides) | done | `report_v2/report_v2.pdf`, `slides_v2/final_slides_v2.pptx` |
| Nov 28 | Job 2: first zip unpacked and inspected, `CHECKS.md`, first `final_project_submission_v2.zip` | see `CHECKS.md` | |
| Nov 28 | Job 3: walkthrough, 8-year-old version, `qa_prep_v2.md`, voice pass | done | `study/final_walkthrough.md`, `study/explain_like_im_8.md`, `study/qa_prep_v2.md` |
| Nov 28 | QA gate (separate read-only reviewer), fixes, final zip | done; findings and actions in `CHECKS.md` sections F and G | `final_project_submission_v2.zip` |

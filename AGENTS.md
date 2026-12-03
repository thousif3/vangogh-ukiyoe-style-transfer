# AGENTS.md: the team and how work moves between agents

The work is organised as a team of agents with separate jobs. Agents talk only through files in the project folder, so any agent (or the student) can see what was decided and why. The Lead Orchestrator runs the roles below in sequence or in parallel. The Red-Team Reviewer is run as a separate read-only reviewer so that it does not grade its own work (the lesson from Project 3, `POSTMORTEM.md` lesson 8).

Skills available at the start of the run, and which ones are used: `humanizer:humanizer` (report prose), `anthropic-skills:pptx` (slides), `anthropic-skills:pdf` (checking report.pdf), `dataviz` (figure style), `anthropic-skills:docx` and the other listed skills were not needed. No LaTeX skill is installed, so LaTeX is written by hand following the Project 3 report.

## Hardware facts that drive scheduling

The hub (`ml.luddy.indianapolis.iu.edu`) shows 32 NVIDIA A16 GPUs with 15,356 MiB each, shared with other users; 24 of them (indices 0 to 23) answer nvidia-smi and about 20 of those were idle at the start (`logs/gpu_proof.txt`). One job uses one GPU. The CycleGAN for each style needs about 4 to 6 GB, one Stable Diffusion 1.5 run in fp16 needs about 5 GB, so one A16 holds one job comfortably. Jobs that are independent run on different idle GPUs in parallel; the Cloud-GPU Guardian picks GPUs that currently show under 1 GB used and under 5 percent utilisation and re-checks before each launch.

## Agent roster

### 1. Planner
- Input: `Final_project.pdf`, `GOAL.md`, `DECISIONS.md`, milestones (results and report draft Nov 25, slides and study kit Nov 27, QA and packaging Nov 29, Nov 30 buffer).
- Decision rule: order steps so that the riskiest unknown comes first (GPU access, downloads, one tiny end-to-end run); when a milestone is at risk, shrink the experiment (fewer images, fewer steps) before touching report, README, slides or study kit quality.
- Output: `PLAN.md`, `PROGRESS.md` updates.
- Handoff: PLAN.md goes to the Red-Team Reviewer for approval, then to the Guardian.

### 2. Cloud-GPU Guardian
- Input: the hub shell.
- Decision rule: no heavy work starts unless `hostname` and `nvidia-smi` prove a cloud GPU; pick idle GPUs by free memory; never run compute on the laptop; stop and tell the student if no GPU is reachable.
- Output: `logs/gpu_proof.txt`, `ENV_REPORT.md`, `results/env_freeze.txt`, `scripts/env_setup.sh`, `scripts/download_assets.sh`.
- Handoff: working environment and a list of idle GPUs to the Data Agent and the Model Agents.

### 3. File-Bridge Agent (added)
- Input: files on the laptop and on the hub.
- Decision rule: move files programmatically and verify with sha256; the hub has no TeX, so the report is compiled on the laptop; nothing is sent to any outside service.
- Output: the same `final_project/` tree on both machines, `logs/sync_checks.txt`.
- Handoff: synced files to whichever agent needs them.

### 4. Reference Reader
- Input: `Final_project.pdf`, the course description, the Project 3 documents (read-only), the CycleGAN, SDEdit, Stable Diffusion, CLIP and Gram-matrix style papers named in the report.
- Decision rule: only facts that can be tied to a named file or paper go forward; anything else is marked as a hypothesis.
- Output: `GOAL.md`, `study/reading_notes.md` (inputs to the report references and the primer).
- Handoff: requirements and the formulas the Model Agents must implement.

### 5. Data Agent
- Input: `scripts/download_assets.sh`, CycleGAN dataset files.
- Decision rule: one shared set of 64 held-out test photos for both styles, fixed seed; training photos come from the Van Gogh photo set for both styles; images are resized to 256 x 256 (short side to 256, centre crop for evaluation, random crop and flip for training).
- Output: `results/data_stats.json`, the data section of the notebook, `results/figures/data_samples.png`.
- Handoff: dataset loaders to the GAN Agent and the Diffusion Agent.

### 6. Model Agent A: CycleGAN
- Input: data loaders, formulas from the Reference Reader.
- Decision rule: write the generator (ResNet blocks), the PatchGAN discriminator and the three losses (least-squares adversarial, cycle consistency, identity) myself in readable code; library code is plumbing only; mixed precision in bf16; checkpoint every 1,000 steps and resume; the same hyper-parameters for both styles.
- Output: notebook section "CycleGAN", `src/gan_models.py`, `src/gan_losses.py`, `src/gan_train.py` (written by notebook cells), `results/gan_<style>/loss_log.csv`, checkpoints in `checkpoints/`.
- Handoff: trained generators to the Experiment Runner.

### 7. Model Agent B: Diffusion (SDEdit)
- Input: Stable Diffusion 1.5 fp16 weights, test photos, style prompts.
- Decision rule: write the SDEdit loop myself with library parts for the VAE, the text encoder and the U-Net (forward noising formula, DDIM update, classifier-free guidance); the same two styles; strength values 0.3 to 0.8; guidance 7.5; 3 seeds per setting.
- Output: notebook section "Diffusion", `src/sdedit.py`, outputs in `results/outputs/`.
- Handoff: stylised images to the Evaluator.

### 8. Experiment Runner
- Input: both model agents' code, the list of idle GPUs.
- Decision rule: run the QUICK_RUN smoke test first; launch long jobs detached (nohup) with logs; resume from checkpoints after any interruption; record GPU, runtime, peak memory.
- Output: `results/runs/*.json`, `logs/*.log`, `PROGRESS.md`.
- Handoff: finished outputs to the Evaluator.

### 9. Evaluator
- Input: stylised outputs, real style images, test photos.
- Decision rule: use metrics that fit the three comparison axes and can be explained to a beginner: style quality (Gram-matrix distance to the real style set, CLIP "painting in this style" score, CLIP-feature KID against the real style set); content preservation (Sobel edge correlation, VGG relu4_2 feature cosine, CLIP image similarity); coherence (high-frequency artefact energy, local-contrast consistency and a written rubric scored on a fixed sample). Every metric gets a sanity check (identity input, shuffled pairs). Mean with standard error over images; seeds reported separately for diffusion.
- Output: `results/metrics.json`, `results/metrics_table.csv`, figures in `results/figures/`.
- Handoff: tables and figures to the Failure-Case Analyst and the Report Writer.

### 10. Failure-Case Analyst
- Input: outputs, metrics, the worst and best images per method.
- Decision rule: choose failure cases by a rule fixed in advance (lowest content score, highest artefact energy, worst CLIP style score), group them by visible pattern, and label every cause as a hypothesis unless an experiment isolates it.
- Output: `results/failures/`, `results/figures/failure_*.png`, notebook section "Failure cases", `study/failure_notes.md`.
- Handoff: grouped failure cases to the Report Writer and the Slides Builder.

### 11. Notebook Builder
- Input: all code and results above.
- Decision rule: one notebook, short sections, a 2 to 3 sentence plain-English note above every code cell, key algorithms written by hand in commented code with the maths in simple words, Restart and Run All works, a QUICK_RUN flag.
- Output: `final_project.ipynb` (built by `scripts/make_notebook.py`, executed on the hub).
- Handoff: executed notebook to the QA Gate, cell map to the Beginner Tutor.

### 12. LaTeX Report Writer
- Input: `results/`, the Project 3 report style (`completed/report.pdf`, read-only).
- Decision rule: 4 to 6 pages, same structure as Project 3; numbers come only from LaTeX macros written by `scripts/make_report_numbers.py`; compile on the laptop with MiKTeX.
- Output: `report/main.tex`, `report/generated/`, `report/figures/`, `report/report.pdf`.
- Handoff: the draft goes to the Humanizer.

### 13. Humanizer
- Input: `report/main.tex`, `slides/` text.
- Decision rule: rewrite prose only (natural voice, varied sentence length, concrete claims); do not touch numbers, equations, citations or tables; recompile and diff the numbers.
- Output: revised `report/main.tex`, `report/humanizer_check.txt`.
- Handoff: final report to the QA Gate and the Slides Builder.

### 14. Slides Builder
- Input: report, figures, the failure analysis, the project log.
- Decision rule: 12 to 15 slides for 20 minutes, one idea per slide, large figures, speaker notes on every slide, personal takeaways drafted from the real log and marked DRAFT FOR ME TO REWRITE IN MY OWN WORDS.
- Output: `slides/final_slides.pptx`, `slides/slide_numbers_check.txt`.
- Handoff: deck to the Red-Team Reviewer and the QA Gate.

### 15. Beginner Tutor
- Input: the notebook, results, report.
- Decision rule: assume no computer-vision background; every concept gets an everyday analogy, then the standard explanation with simple maths, then the usual beginner mistakes; point to exact notebook cells.
- Output: `study/primer.md`, `walkthrough.md`, `scripts.md`, `qa_prep.md` (30 or more questions), `quiz.md`, `cheatsheet.md`.
- Handoff: kit to the QA Gate (it checks the kit against the code).

### 16. Red-Team Reviewer (read-only, separate from the builders)
- Input: shortlisted topics, `PLAN.md`, then report draft, slides, study kit.
- Decision rule: ask "what would make the professor mark this down, and which question could the student not answer?"; list findings with severity; approve only when blocking findings are fixed.
- Output: `reviews/redteam_topics.md`, `reviews/redteam_plan.md`, `reviews/redteam_final.md`.
- Handoff: findings back to the owning agent.

### 17. QA Gate
- Input: everything.
- Decision rule: check every item of the Step 9 list; failures go back to the owning agent with the evidence; the gate re-runs until all items pass; numbers in the report and slides are checked automatically against `results/` (`scripts/check_numbers.py`).
- Output: `QA_REPORT.md`.
- Handoff: pass or fail list to the Packager.

### 18. Packager
- Input: a passing QA report.
- Decision rule: archive only what is needed to run and grade; leave out raw datasets, large weights and caches; write `MANIFEST.md` of everything created on the server with sizes; write `cleanup.sh` that removes only what this project created (it is not run).
- Output: `final_project_submission.zip`, `MANIFEST.md`, `cleanup.sh`, `README.md`.
- Handoff: final message to the student.

## Parallel schedule

| Window | Runs in parallel |
|---|---|
| Setup | environment install and downloads on the hub, while the Planner, Reference Reader and Red-Team Reviewer work on documents on the laptop |
| Training | CycleGAN Van Gogh on GPU a, CycleGAN Ukiyo-e on GPU b, SDEdit sweeps on GPU c, while the Notebook Builder writes the evaluation cells and the Report Writer prepares the LaTeX skeleton |
| After results | Evaluator, then Failure-Case Analyst; Report Writer, Slides Builder and Beginner Tutor work in parallel on the same finished files |

## What the student must still do

Download the final files from the hub, rewrite the personal takeaways in their own words, rehearse with `study/quiz.md`, and submit on Canvas. `cleanup.sh` is ready but is not run.

## What actually happened (honest account of the roles)

The roles above describe the intended division of work. In practice the Lead Orchestrator (one Claude Code session) carried out the roles Planner, Cloud-GPU Guardian, File-Bridge, Reference Reader, Data, both Model Agents, Experiment Runner, Evaluator, Failure-Case Analyst, Notebook Builder, Report Writer, Humanizer (through the `humanizer` skill), Slides Builder, Beginner Tutor, QA Gate and Packager itself. Only the Red-Team Reviewer was a separate agent: a read-only reviewer was started for the topic shortlist and plan (`reviews/redteam_topics_plan.md`) and again for the finished report, slides and study kit (`reviews/redteam_final.md`). The QA Gate was run by the orchestrator, so it is not an independent check; the independent check is the second red-team review. The File-Bridge Agent was needed because the GPU server has no direct file transfer: a small local server and a script in the Jupyter page moved files, and after the university login expired the terminal connection was used instead.

# PLAN.md

Milestones from the brief: results and report draft Nov 25; slides and study kit Nov 27; QA and packaging Nov 29; Nov 30 is buffer (deadline Nov 30, 11:59 PM Indy time). The notebook must run after every step. Riskiest unknowns first. If a milestone is at risk, the experiment shrinks first (fewer test images, fewer sweep points, fewer GAN steps); report, README, slides and study kit keep their quality.

## Unknowns, ordered by risk

| # | Unknown | How it is removed | Status |
|---|---|---|---|
| U1 | Is a cloud GPU reachable? | `hostname` and `nvidia-smi` on the hub | done: `logs/gpu_proof.txt` (24 of 32 A16 GPUs usable, 15 GB each) |
| U2 | Can the hub download datasets and models? | `curl` checks, then `scripts/download_assets.sh` | internet and Hugging Face reachable; downloads running |
| U3 | Does PyTorch see the GPU in a new venv under the project folder? | `scripts/env_setup.sh` prints `torch.cuda.is_available()` | running |
| U4 | Does Stable Diffusion 1.5 run in fp16 on one A16 within the shared memory? | Step 4 tiny run, `torch.cuda.max_memory_allocated()` | open |
| U5 | How many CycleGAN steps per minute on an A16, and are the outputs sensible after a few hundred steps? | Step 3 smoke test (300 steps, loss values and one image grid) | open |
| U6 | Do the metrics behave? | Step 5 sanity tests: identity gives content 1.0; shuffled pairs give low content; real paintings score high style | open |

## Steps

Each step ends with a line in `PROGRESS.md`. "Verify" is what must be true before the next step starts.

| Step | Work | Cells and files | Verify | Budget (finish by) |
|---|---|---|---|---|
| 0 | Environment, downloads, GPU proof | `scripts/env_setup.sh`, `scripts/download_assets.sh`, `ENV_REPORT.md` | CUDA visible; datasets counted; SD and CLIP load | Nov 22 |
| 1 | Notebook skeleton with `QUICK_RUN`, seeds, config, GPU proof cell, helper to find idle GPUs | `scripts/make_notebook.py`, section 1 to 2 of the notebook | the skeleton cells run in `QUICK_RUN` mode on the hub | Nov 22 |
| 2 | Data section: loaders, test sample, sample figure | section 3, `results/data_stats.json`, `results/figures/data_samples.png` | counts match the dataset; 64 test images saved | Nov 22 |
| 3 | CycleGAN: generator, discriminator, three losses, trainer with resume. Smoke test of 300 steps, then launch both full runs detached on two idle GPUs | section 4, `src/gan_*.py` | shapes (1,3,256,256); loss values finite; identity input leaves generator output close to input after the identity loss is on; steps per minute measured and the step count fixed | Nov 22 start, training ends Nov 23 |
| 4 | SDEdit: noising formula, DDIM loop, guidance; checks; sweeps for both styles on a third GPU | section 5, `src/sdedit.py` | at strength 0 the output equals the VAE round trip of the input; forward-noise variance matches the formula; one sample per strength shown | Nov 23 |
| 5 | Metrics with sanity tests | section 6, `src/metrics.py` | the three sanity tests in U6 pass and are printed | Nov 23 |
| 6 | Evaluation: metric tables, trade-off curves, equal-content comparison, timing and memory, figures | section 7, `results/metrics*.json`, `results/figures/` | every number comes from a JSON written by the code | Nov 24 |
| 7 | Failure cases: rule-based selection, grouping, rubric on a fixed sample | section 8, `results/failures/` | rule fixed before looking; groups named; causes labelled as hypotheses | Nov 24 |
| 8 | Notebook executed top to bottom on the hub (training cells skip when checkpoints exist; `QUICK_RUN=True` also tested) | `final_project.ipynb` | no error output; every code cell has a note above it (checked by script) | Nov 24 |
| 9 | Report: LaTeX skeleton and numbers macros first, then text, compile, Humanizer, recompile | `report/main.tex`, `report/generated/`, `report/report.pdf` | 4 to 6 pages; no `??`; numbers identical before and after the Humanizer | Nov 25 draft, Nov 26 final |
| 10 | Slides (12 to 15) with speaker notes; study kit in parallel | `slides/final_slides.pptx`, `study/*` | notes on every slide; numbers match `results/`; study kit cell references exist | Nov 27 |
| 11 | Red-team review of report, slides, kit; fixes | `reviews/redteam_final.md` | blocking findings closed | Nov 28 |
| 12 | QA gate, package, `MANIFEST.md`, `cleanup.sh` (not run), final zip and test extraction | `QA_REPORT.md`, `final_project_submission.zip` | all 8 gate items pass | Nov 29 |

## Compute plan

| Job | GPU | Expected time | Notes |
|---|---|---|---|
| CycleGAN Van Gogh | idle GPU a | 1.5 to 2.5 h (set after Step 3 timing) | checkpoints every 1,000 steps |
| CycleGAN Ukiyo-e | idle GPU b | same | same hyper-parameters |
| SDEdit sweeps, 2 styles x 6 strengths x 64 photos x 3 seeds = 2,304 images | idle GPU c | about 1 to 2 h at 3 to 5 s per image | the seed count shrinks to 1 for strengths 0.3 and 0.4 if time runs short |
| Metrics | GPU c after the sweeps | about 15 min | VGG-19 and CLIP features |

If another user takes a GPU, the Guardian re-picks an idle one and the job resumes from its checkpoint.

## Contingencies (decided now so no time is lost later)

- GAN outputs still poor after the planned steps: keep the run, report it honestly, and add the checkpoints from earlier steps as a "training progress" figure (this is itself an insight).
- SDEdit memory error: enable attention slicing and the fp16 VAE tiling flags; if still failing, use 384 x 384.
- Hugging Face model download blocked: use the public mirror of the same weights; if all blocked, stop and tell the student (brief rule).
- Clock pressure: cut the strength list to 0.4, 0.6, 0.8 and the seed list to 1 before touching deliverable quality.

## Changes after red-team (Nov 22, see reviews/redteam_topics_plan.md)

1. GAN schedule: after the 300-step smoke test measures steps per minute, set the step count to fill roughly 6 to 8 hours per style (target at least 60,000 steps if speed allows), with snapshots at 5k, 10k, 20k, 40k steps and the end. Results are not due until Nov 25, so the longer run fits. If a GPU is lost, training resumes from the last checkpoint.
2. Evaluation follows PROTOCOL.md (written before any result): non-CLIP primary style metrics, testA references, calibration on real paintings and photos, pre-declared equal-content rule, prompts chosen on 8 validation photos.
3. Added experiments: prompt-only control (neutral prompt, strength 0.6, guidance sweep 3, 7.5, 12).
4. Schedule corrections: Steps 1 to 3 may spill to Nov 23; SDEdit time estimates are multiplied by 2 to 3 (sweeps run on three GPUs in parallel).
5. Comprehension step, Nov 25 to 26: the student explains from memory the CycleGAN losses, the SDEdit noising formula, the DDIM step and classifier-free guidance, and one metric per axis, and says which parts are library code. `study/qa_prep.md` and `study/quiz.md` are built for this, and the report and README state which parts are library code.
6. The small generator weights (about 30 MB each) and the executed notebook go into the zip.

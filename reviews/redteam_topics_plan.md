# Red-team review: topics and plan (round 1)

Reviewer: a separate read-only reviewer that read Final_project.pdf, GOAL.md, DECISIONS.md and PLAN.md. Date: Nov 22, 2026. Outcome: "PLAN APPROVED" on condition that the blocking changes below are made. The changes are made in PLAN.md (section "Changes after red-team"), DECISIONS.md D15 to D22 and PROTOCOL.md.

## Attacks on the shortlist
- C01 (chosen): the comparison could look like a strawman. A GAN trained for 20k batch-1 steps is far below the paper's 200 epochs, while Stable Diffusion was pretrained on billions of images and is told the artist's name. Unanswerable questions as designed: "Why is your CLIP style score not circular?" and "Why is this GAN fair?"
- C11: no training, so it reads as calling a library; its CLIP score is circular because SD 1.5 uses a CLIP text encoder; weak fit to what the course taught.
- C08: low scores next to BLIP look like a failure; teacher forcing, beam search and CIDEr all need explaining; little visual impact.
- Ranking by the reviewer: C01 first; C08 slightly more defensible than C11. No change to the choice.

## Gaps against Topic 1 basic as written
1. The "same transfer" is asymmetric: the GAN learns style from example paintings, SDEdit gets it from a text name. Must be stated in the report.
2. Coherence has no validated number.
3. The diffusion part uses a library U-Net, VAE and CLIP. The report and README must say exactly which parts are my code and which are library code.

## Required changes and how each was handled
| # | Severity | Change | Handled in |
|---|---|---|---|
| 1 | BLOCKING | Train the GAN much longer (fill the time available, at least 60k steps if speed allows); evaluate snapshots so under-training is itself a reported curve | PLAN, D15 |
| 2 | BLOCKING | Style metrics: reference = held-out real paintings (testA); primary metrics are not CLIP-based (VGG Gram distance and a painting-vs-photo probe on frozen VGG features); CLIP is secondary with a stated caveat and prompts different from the SDEdit prompts | PROTOCOL, D16 |
| 3 | BLOCKING | Coherence: calibrate artefact metrics on real paintings and real photos | PROTOCOL, D17 |
| 4 | BLOCKING | Pre-register the protocol before looking at results: one preprocessing, prompts chosen on 8 validation photos disjoint from the 64 test photos, the equal-content rule with one named content metric | PROTOCOL (written before any result existed), D18 |
| 5 | BLOCKING | Schedule a comprehension step on Nov 25 to 26 where the student explains the losses, the noising formula, the DDIM step and guidance, and one metric per axis, and states which parts are library code | PLAN, study kit |
| 6 | nice | Prompt-only control: neutral prompt at strength 0.6 plus a guidance sweep | PLAN, D19 |
| 7 | nice | Fewer metrics (2 per axis as primary), paired bootstrap confidence intervals, 3 seeds only on a subset | D20 |
| 8 | nice | Rebudget the schedule (SDEdit time x2 to 3), ship generator weights and an executed notebook in the zip | PLAN, D21 |

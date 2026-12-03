# DECISIONS.md

Every choice that was ambiguous, with the reason. Dates are 2026. Newest decisions are at the bottom of each section.

## A. Topic choice (Step 2)

### A1. Scoring table

Scores are 0 to 10 per criterion; weights in the header. Total = sum(score x weight / 10), maximum 100. "Risk" is scored so that 10 means low risk from downloads and VRAM. Every candidate has a listed-topic core (Topic 1 or 2 as written in `Final_project.pdf`), except C14, which is a custom topic and would need instructor approval that cannot be obtained in this run.

| ID | Candidate | Beginner (30) | On time on the GPU (20) | Course fit (15) | Rigor (15) | Visual (10) | Risk (10) | Total |
|---|---|---|---|---|---|---|---|---|
| C01 | T1-basic: CycleGAN (own code) vs SDEdit (own loop), Van Gogh and Ukiyo-e, content/style trade-off curve | 9 | 8 | 10 | 9 | 10 | 7 | **88.5** |
| C11 | T2-adv: Stable Diffusion 1.5 guidance, steps and scheduler study with CLIP score | 8 | 8 | 8 | 7 | 9 | 8 | 79.5 |
| C08 | T2-basic: CNN-LSTM captioner from scratch on Flickr8k vs pretrained BLIP | 9 | 6 | 9 | 8 | 5 | 7 | 76.5 |
| C02 | T1-basic: pretrained AnimeGAN-style generator vs SD img2img, one style | 8 | 9 | 7 | 5 | 8 | 8 | 76.0 |
| C03 | T1-basic: CycleGAN vs InstructPix2Pix edit prompts, one style | 8 | 7 | 8 | 6 | 9 | 6 | 74.0 |
| C12 | T2-adv: text-to-image attribute-binding and counting failure benchmark | 7 | 7 | 7 | 8 | 8 | 7 | 72.5 |
| C09 | T2-basic: BLIP vs GIT vs ViT-GPT2 zero-shot on COCO, CIDEr and hallucination audit | 7 | 8 | 8 | 7 | 4 | 8 | 71.5 |
| C10 | T2-basic: caption, regenerate the image, round-trip consistency | 7 | 6 | 8 | 8 | 8 | 6 | 71.0 |
| C05 | T1-basic: CycleGAN vs SDEdit on satellite-to-map style | 7 | 7 | 8 | 7 | 6 | 6 | 69.5 |
| C13 | T2-adv: tiny class-conditional diffusion from scratch on CIFAR-10 | 8 | 5 | 7 | 7 | 5 | 8 | 68.0 |
| C14 | Custom: does style transfer change what an object detector sees? (needs approval) | 6 | 6 | 7 | 9 | 7 | 6 | 67.0 |
| C04 | T1-basic: CUT (contrastive unpaired translation) vs diffusion | 5 | 6 | 9 | 7 | 8 | 6 | 65.0 |
| C06 | T1-adv: Stable Video Diffusion image-to-video, motion-strength study | 7 | 4 | 6 | 5 | 10 | 3 | 58.5 |
| C07 | T1-adv: AnimateDiff / I2VGen-XL image-to-video comparison | 6 | 3 | 6 | 6 | 10 | 3 | 55.0 |

Reasons for the lowest scores: C06 and C07 need 16 GB or more of VRAM for the video models (the A16 has 15 GB) and evaluating motion quality is hard to explain; C04 needs a contrastive loss that is hard to explain to a beginner; C14 needs approval.

No custom candidate scored clearly above the listed-topic winner, so no `proposal/proposal.tex` was written.

### A2. Shortlist and red-team

Shortlist: C01, C11, C08. The Red-Team Reviewer's attack and my response are in `reviews/redteam_topics_plan.md`. Summary of the attack on each:

- C01: the professor may ask why diffusion "style transfer" is not just a prompt; whether the GAN was trained long enough to be fair; how content preservation was measured; how coherence can be a number. Counter: SDEdit is implemented from the noising formula, strength sweeps make the comparison fair, three metric families are explained, coherence uses a rubric plus artefact measurements and says so.
- C11: prompt-only study is easy to dismiss as "just calling a library"; weak link to what the course taught about training.
- C08: captioning from scratch on Flickr8k gives low scores that look like a failure; little visual impact.

### A3. Decision

**Chosen: C01**, a Topic 1 basic-level project (GAN style transfer, then diffusion style transfer, then a comparison). Three lines of justification:

1. It meets the listed topic exactly as written, and the twist (a strength sweep and an equal-content comparison) makes the comparison fair and gives more insight than one arbitrary setting each.
2. Both algorithms can be explained from an everyday analogy (forger and detective with a "translate back" check; add noise and then remove it with a text hint) and both write-ups connect to the course's GAN, diffusion, CLIP and image-processing topics.
3. It fits the available GPUs: two CycleGANs train in parallel on two idle A16 GPUs in about 1.5 to 2.5 hours each, and the diffusion sweeps need no training.

## B. Decisions log

| ID | Decision | Reason |
|---|---|---|
| D1 | The Project 3 folder in the workspace is `completed/`, not `p3`. It is treated as `p3`: read-only, nothing written into it, nothing copied. | The brief says "folder named p3"; the only prior-project folder present is `completed/`, and its README says it is Project 3. |
| D2 | All compute runs on the hub (`ml.luddy.indianapolis.iu.edu`), project root `~/final/final_project/`. The laptop only holds a mirror of text files and compiles the LaTeX. | Brief rule 4; lesson 1 from Project 3. `~/final` is the folder the student created for this project. |
| D3 | A small bridge moves files between the laptop and the hub: a loopback-only HTTP server on the laptop (serves one folder) and the browser page of the hub's Jupyter. Terminals on the hub are driven through Jupyter's terminal websocket. | Project 3 lost time retyping files; this is faster and can be verified with sha256. Nothing leaves the two machines. |
| D4 | Styles: **Van Gogh** and **Ukiyo-e**, both starting from landscape photographs. | Public-domain artists; very different looks (thick swirling brushwork vs flat colour with outlines) so the comparison does not depend on one style. Datasets: CycleGAN `vangogh2photo` and `ukiyoe2photo` (Zhu et al. 2017). |
| D5 | One shared set of 64 held-out test photos (seeded random sample of `vangogh2photo/testB`) for both styles; training photos for both GANs come from `vangogh2photo/trainB`. | Same inputs for both styles and both methods keeps the comparison fair and keeps downloads small. |
| D6 | Resolution 256 x 256 for the GAN; the diffusion model works at 512 x 512 internally (its native size) and its outputs are resized to 256 x 256 for scoring. | CycleGAN is standard at 256; Stable Diffusion 1.5 gives poor results far from 512. |
| D7 | CycleGAN: ResNet generator with 6 residual blocks (the paper uses 9 at 256 px), 70 x 70 PatchGAN discriminators, least-squares GAN loss, cycle weight 10, identity weight 5, Adam lr 2e-4 (beta1 0.5), linear decay over the second half, image pool of 50, bf16 mixed precision, batch size 1, about 20,000 steps per style (final number set after the smoke test). | Fits the time budget while staying close to the published recipe; deviations are listed in the report. |
| D8 | Diffusion method: SDEdit (Meng et al. 2022) on Stable Diffusion 1.5 (`stable-diffusion-v1-5/stable-diffusion-v1-5`, fp16), written as an explicit loop: encode with the VAE, noise to timestep t0 = strength x T, denoise with DDIM and classifier-free guidance 7.5, 50 steps scaled by strength. Strengths 0.3, 0.4, 0.5, 0.6, 0.7, 0.8; three seeds. | Same prompt for every photo, a knob that trades content for style, and easy to explain. Same weights for both styles (only the prompt changes). |
| D9 | Metrics: style (Gram-matrix distance on VGG-19 features, CLIP painting-vs-photo score, CLIP-feature KID); content (Sobel edge correlation, VGG relu4_2 cosine, CLIP image similarity); coherence (high-frequency artefact energy, local-contrast consistency, and a written rubric on a fixed sample). | Each is explainable to a beginner and ties to course topics (gradients, filtering, CLIP). FID is not used because 64 test images are too few for a stable estimate. |
| D10 | The rubric scores are my own ratings (and those of the AI assistant that built the project) of a fixed sample of images; the student is asked to re-rate. They are labelled as ratings, not measurements. | Honest labelling; Real-numbers-only rule. |
| D11 | Single training seed per GAN (seed 0); three seeds for the diffusion method. | Time. The report says so and does not claim statistical conclusions about GAN training variance. |
| D12 | Notebook code is written in cells, and long training cells write module files (`%%writefile`) that are launched as detached processes on separate GPUs, with resume from checkpoints. | Training takes hours and must survive a dropped session; two styles train in parallel. |
| D13 | LaTeX is compiled on the laptop with MiKTeX (already installed). | The hub has no TeX (Project 3 lesson); compiling LaTeX is light work. |
| D14 | GPUs 24 to 31 report "Unable to determine the device handle" on the hub; only GPUs 0 to 23 are used. | Observed in `logs/gpu_proof.txt`. |
| D15 | GAN training is lengthened to fill 6 to 8 hours per style (step count fixed after the smoke test); snapshots evaluated. Supersedes the 20,000-step figure in D7. | Red-team blocking item 1. |
| D16 | Primary style metrics are VGG Gram distance and a painting-vs-photo probe; references are held-out testA paintings; CLIP is secondary with a circularity caveat. Supersedes D9 where they differ. | Red-team blocking item 2. |
| D17 | Coherence metrics are calibrated on real paintings and photos | Red-team blocking item 3. |
| D18 | `PROTOCOL.md` was written before any result existed. | Red-team blocking item 4. |
| D19 | A prompt-only control (neutral prompt, guidance sweep) is added. | Answers "isn't this just a prompt?". |
| D20 | Primary metrics are limited to two per axis; paired bootstrap intervals are used. | Easier to explain; honest uncertainty. |
| D21 | Generator weights (about 30 MB each) and the executed notebook are included in the zip. | Lets a reader re-run the evaluation without hours of training. |
| D22 | The dataset photos are 256 x 256 originals, so SDEdit upsamples them to 512 (bicubic); this is a stated limitation. | No larger originals exist in the dataset. |

## C. Follow-up decisions (Nov 28, 2026; see AGENTS_FOLLOWUP.md)

| ID | Decision | Reason |
|---|---|---|

# final_walkthrough.md: the whole project, from start to end

For Thousifuddin Shaik. Every claim names the file it comes from in brackets. Where the project files and logs say nothing, the text says "not in the logs" instead of guessing. Numbers are copied from `results/` (mostly `results/headline.json`, `results/metrics/`, and the values the report prints from them). The explanation for an 8-year-old is `study/explain_like_im_8.md`; 20 grader-style questions are in `study/qa_prep_v2.md`.

A note on words. A **GAN** is two networks that train against each other. A **diffusion model** makes pictures by removing noise step by step. **Style transfer** means keeping what a picture shows and changing how it looks. **Content** is what is in the picture, **style** is how it is painted.

## 1. What the project is and the question it answers

The assignment (Topic 1, basic level) asks for style transfer with a GAN, the same transfer with a diffusion model, and a comparison on style quality, content preservation and overall image coherence [`../Final_project.pdf`, `GOAL.md` section 1]. We turn landscape photographs into two painting styles, Van Gogh and Ukiyo-e (Japanese woodblock prints), once with a CycleGAN and once with SDEdit on Stable Diffusion 1.5 [`README.md`, `DECISIONS.md` D4, D8].

The question is: **at the same amount of preserved scene, which method gives pictures closer to real paintings, and what does each cost?** The twist is that diffusion has a knob, the *strength* (how much noise is added to the photo first). A low strength keeps the photo, a high one repaints it. So the GAN, which is one point, is compared with the whole trade-off curve of diffusion and also at equal content [`GOAL.md` section 1, `PROTOCOL.md`, `report/sec_intro.tex` Section 1].

## 2. Why this topic and not the others

Fourteen candidates were scored in a table with weights (beginner-friendliness 30, fits the GPU time 20, course fit 15, rigour 15, visual result 10, low risk 10) [`DECISIONS.md` A1]:

| Rank | Candidate | Total |
|---|---|---|
| 1 | C01: Topic 1 basic, CycleGAN against SDEdit, two styles, trade-off curve | 88.5 |
| 2 | C11: Topic 2 advanced, Stable Diffusion guidance and steps study | 79.5 |
| 3 | C08: Topic 2 basic, CNN-LSTM captioner against BLIP | 76.5 |
| 4 | C02: pretrained anime GAN against img2img, one style | 76.0 |
| 5 | C03: CycleGAN against InstructPix2Pix | 74.0 |

The video options (C06, C07) scored lowest because the video models need 16 GB or more and the A16 GPU has 15 GB; a custom topic (C14) would need the instructor's approval [`DECISIONS.md` A1]. Three reasons for C01: it matches the listed topic exactly, both algorithms can be explained with an everyday comparison, and it fits the GPUs [`DECISIONS.md` A3]. A separate read-only reviewer attacked the shortlist (C01, C11, C08) and the plan before anything was run [`reviews/redteam_topics_plan.md`]. The scoring was written by the Claude Code session; the logs do not record a separate decision by either teammate [`CONTRIBUTIONS.md`].

## 3. How we did it, step by step

All dates are 2026 and, unless noted, Nov 22 [`PROGRESS.md`].

1. **Read the rules.** The assignment, the course description and the Project 3 documents (read only; the folder is called `completed/`, see `DECISIONS.md` D1) [`GOAL.md`].
2. **Prove a cloud GPU.** The university server `ml.luddy.indianapolis.iu.edu` shows 32 NVIDIA A16 GPUs; GPUs 0 to 23 answer, 24 to 31 do not and were not used (D14) [`results/gpu_proof.txt`, `ENV_REPORT.md`].
3. **Set up and download.** A Python 3.12 environment with PyTorch 2.11.0, diffusers 0.43.0, transformers 5.24.0 [`results/env_freeze.txt`, `results/headline.json`]; the two datasets, Stable Diffusion 1.5 fp16, CLIP and VGG-19 were downloaded by `scripts/download_assets.sh`.
4. **Choose the topic and plan** (section 2), then a reviewer attacked the plan. Changes after the attack [`PLAN.md` "Changes after red-team", `DECISIONS.md` D15 to D20]:
   - train the GAN much longer (the first plan was about 20,000 steps; the final run is 80,000 per style);
   - use style metrics that do not come from the diffusion model's own text encoder (VGG-based first, CLIP only secondary);
   - calibrate the coherence measures on real paintings and photos;
   - write the evaluation rules in `PROTOCOL.md` **before** any result existed;
   - add a "is it just the prompt?" control.
5. **Write and smoke-test the CycleGAN.** A 300-step test ran at about 0.3 s per step on an A16 [`PROGRESS.md`; the log `logs/smoke_gan.log` is not in the archive].
6. **Write and smoke-test SDEdit.** One image took 6.3 s at strength 0.5 and 9.7 s at 0.8, with 2.8 GB peak GPU memory [`PROGRESS.md`; `logs/smoke_strip.png` is in the archive, `logs/smoke_sdedit.log` is not].
7. **Build the notebook** from source parts (`notebook_src/`, `scripts/make_notebook.py`) with a `QUICK_RUN` switch, and test it end to end in quick mode on the server [`PROGRESS.md`; evidence `logs/nbconvert_quick.log` is not in the archive].
8. **Full run.** Both CycleGANs trained 80,000 steps each as detached processes on two GPUs (indices 0 and 3), about 6.4 hours each; diffusion sweeps produced 1,280 images on another GPU; both trainings reached step 80000 by 2026-11-23 06:45 UTC [`PROGRESS.md`, `logs/hub_status.json`, `results/headline.json`]. Then evaluation and figures. The executed notebook has 92 cells and 0 error outputs [`QA_REPORT.md` item 2].
9. **Copy the results to the laptop.** The university login expired during the long run; training was not affected, but the file page stopped working. Results were copied through the terminal connection and their sizes checked [`PROGRESS.md` note].
10. **Report, slides, study kit, reviews, packaging.** The report is generated from result files by `scripts/make_report_numbers.py`; the prose got a humanizer pass [`report/humanizer_check.txt` in the first version]; a separate reviewer attacked the report, slides and kit twice and the findings were fixed [`reviews/redteam_final.md`]; the zip was built and tested [`QA_REPORT.md`].
11. **Nov 24.** A line-by-line wording check found overclaims ("the GAN is ahead at every strength" is true only for the two style metrics, and for Ukiyo-e S2 at strength 0.8 the gap is smaller than the seed noise) [`QA_REPORT.md` "Nov 24 pass"].

### What failed or went wrong, and how it was handled

| Problem | How it was handled | Source |
|---|---|---|
| The first GAN plan was too short (about 20,000 steps) | Lengthened to 80,000 steps per style and snapshots at 5k, 10k, 20k, 40k, 60k steps were evaluated | `DECISIONS.md` D7, D15 |
| Danger of choosing a comparison that flatters one method | Evaluation rules written first; equal-content rule fixed in advance; paired bootstrap intervals | `PROTOCOL.md`, D18, D20 |
| The prompt-selection rule needed a content score that no candidate reached | The code fell back to the painting probability; logged as a protocol deviation | `PROTOCOL.md`, `report/sec_results.tex` Limitations |
| The report said guidance uses "with and without the text prompt", but the code uses a negative prompt as the second branch | Report, slides, notebook notes and study kit corrected | `reviews/redteam_final.md` finding 1 |
| The GAN's Gram distance (0.381) is lower than that of real Van Gogh paintings (0.590), which looks impossible | Explained: S1 is the distance to the *average* Gram matrix of paintings, so it rewards "close to the average style", not authenticity | `reviews/redteam_final.md` finding 3, `report/sec_results.tex` |
| KID looked like it favoured SDEdit | It does only at strength 0.6, where SDEdit keeps much less of the photo; at strength 0.4 the two are close | `reviews/redteam_final.md` finding 2 |
| The university login expired mid-run | Files copied through the terminal with size checks | `PROGRESS.md` |
| The metrics favour the GAN while SDEdit at strength 0.6 to 0.8 looks more like the painter to the eye | Reported as a disagreement; no winner claimed; reasons given as untested hypotheses | `report/sec_results.tex` Section 7 |

## 4. The data

| Item | Fact | Source |
|---|---|---|
| Source | The CycleGAN datasets `vangogh2photo` and `ukiyoe2photo` from the authors' server at Berkeley (Zhu et al. 2017) | `scripts/download_assets.sh`, `DECISIONS.md` D4 |
| Size | Van Gogh paintings: 400 train, 400 test. Ukiyo-e prints: 562 train, 263 test. Landscape photos: 6,287 train, 751 test. All 256×256 RGB | `results/data_stats.json` |
| Licence | Public, free-to-use sources; not independently re-verified here | |
| Download size | About 4.5 GB is claimed in `README.md`; the log that would show it is not in the archive. The server holds 608.6 MB of data and 4.2 GB of caches | `MANIFEST.md` |
| Split used | 64 test photos drawn at random (seed 0) from the photo test split, used for both styles and both methods; 8 further photos kept apart only to choose prompts; the held-out test paintings are the style reference for every metric, so the GAN gets no advantage from its training paintings | `src/data.py` `select_photo_splits`, `results/test_photos.txt`, `results/val_photos.txt`, `DECISIONS.md` D5 |
| Photos for training | Both GANs train on `vangogh2photo/trainB` (one shared photo set) | `src/data.py` line 12, D5 |
| Cleaning | **No cleaning step is in the logs.** Images are used as downloaded | |
| What the pipeline does | Training: resize to 286, random crop 256, random flip, scale to [-1, 1]. Evaluation: read at 256, values 0 to 1. Stable Diffusion: upsample 256 to 512 (bicubic), encode, denoise, decode, resize back to 256 | `src/data.py` `ImageFolderDataset`, `load_rgb`; `src/sdedit.py` `sdedit` |
| Known data issues | Dataset photos are only 256 pixels (no larger originals; D22). Also the failure analysis found dark and framed photos cause GAN failures | `DECISIONS.md` D22, `study/failure_notes.md`, `report/sec_data.tex` |

## 5. Every model we used

None of these were called through an API; everything ran locally on the GPU server, either as a pretrained download or trained from scratch by us.

| Model | Size | Where from | Pretrained (downloaded) or trained/fine-tuned by us? | Hardware |
|---|---|---|---|---|
| CycleGAN generators `G_p2a` (photo to painting) and `G_a2p` (painting to photo); ResNet with 6 residual blocks | 7,837,699 parameters each | Written for this project (`src/cyclegan.py`) following Zhu et al. 2017 | **Trained by us from random weights**, 80,000 steps per style, batch size 1, bf16 | One NVIDIA A16 (15 GB) per style, about 6.4 h (Van Gogh) and 6.3 h (Ukiyo-e), peak 0.77 GB at inference [`results/gan_param_counts.json`, `results/headline.json`] |
| CycleGAN discriminators `D_a`, `D_p`; 70×70 PatchGAN | 2,764,737 parameters each | Same | **Trained by us** (used only during training) | Same |
| Stable Diffusion 1.5 (U-Net, VAE, CLIP text encoder), fp16 | About 2.5 GB download (per a comment in `scripts/download_assets.sh`); per-part parameter counts **not in the logs** | Hugging Face, `stable-diffusion-v1-5/stable-diffusion-v1-5` | **Existing, pretrained, downloaded and run on the server GPU; not an API, not fine-tuned.** We wrote only the noising, DDIM, guidance and loop around it (`src/sdedit.py`) | One A16 GPU, 7.68 s per image averaged over 1,280 images, peak 2.82 GB [`results/headline.json`] |
| VGG-19 (ImageNet weights) | Not in the logs | `torchvision` | **Existing**, frozen; used for the Gram distance, content cosine and probe features (`src/metrics.py`) | Same GPU |
| CLIP ViT-B/32 | Not in the logs | Hugging Face, `openai/clip-vit-base-patch32` | **Existing**, frozen; secondary scores and KID only | Same GPU |
| Painting probe: logistic regression on frozen VGG feature summaries (2,944 numbers per image) | 2,944 weights plus a bias (`src/metrics.py` `PaintingProbe`) | Written for this project | **Trained by us** on paintings against photos for each style; held-out accuracy 98.8% (Van Gogh) and 99.2% (Ukiyo-e) [`report/sec_metrics.tex`, `results/metrics/probe_validity.json`] | Same GPU |

Library code was used for plumbing only (PyTorch layers and optimisers, `diffusers`, `transformers`, image loading) [`report/sec_methods.tex`]. Everything that was written for the project was written with AI coding assistance under Thousifuddin Shaik's direction [`report/sec_team.tex`].

## 6. Main results

All values are means over the 64 test photos unless stated [`results/metrics/summary.csv`; `results/headline.json`]. S1 (lower is closer to real paintings), S2 (painting probability, higher is more painting-like), C1 (content kept, higher is more of the photo).

**Van Gogh**

| Method | S1 | S2 | C1 |
|---|---|---|---|
| CycleGAN (final) | 0.381 | 0.998 | 0.558 |
| SDEdit, strength 0.3 | 0.677 | 0.154 | 0.629 |
| strength 0.4 | 0.635 | 0.341 | 0.506 |
| strength 0.5 | 0.615 | 0.562 | 0.404 |
| strength 0.6 | 0.608 | 0.772 | 0.322 |
| strength 0.7 | 0.599 | 0.905 | 0.261 |
| strength 0.8 | 0.572 | 0.958 | 0.224 |

**Ukiyo-e**

| Method | S1 | S2 | C1 |
|---|---|---|---|
| CycleGAN (final) | 0.470 | 0.930 | 0.549 |
| SDEdit, strength 0.3 | 0.692 | 0.080 | 0.657 |
| strength 0.4 | 0.662 | 0.246 | 0.544 |
| strength 0.5 | 0.611 | 0.558 | 0.424 |
| strength 0.6 | 0.573 | 0.775 | 0.321 |
| strength 0.7 | 0.551 | 0.903 | 0.262 |
| strength 0.8 | 0.541 | 0.915 | 0.221 |

Anchors: real Van Gogh paintings have S1 0.590 and S2 0.998, real photos 0.904 and 0.031 [`report_full` calibration values, `results/metrics/calibration.json`].

**Equal content** (for each photo, the SDEdit strength whose C1 is closest to the GAN's, within 0.05; SDEdit minus GAN, paired bootstrap, 10,000 resamples) [`results/metrics/equal_content.json`]:

| | Photos used (of 64) | S1 difference | S2 difference | Median matched strength |
|---|---|---|---|---|
| Van Gogh | 45 (19 left out) | +0.289 [+0.256, +0.325] | -0.788 [-0.867, -0.701] | 0.40 |
| Ukiyo-e | 38 (26 left out) | +0.221 [+0.130, +0.312] | -0.789 [-0.862, -0.711] | 0.40 |

Reading: at the same amount of preserved photo, SDEdit is farther from real paintings (higher S1) and less painting-like (lower S2), and no interval touches zero. Coherence proxies at equal content: H1 (uniformity) +0.172 and +0.138, H2 (fine detail) -0.024 and -0.031, all intervals exclude zero. At strength 0.8 the two methods are tied on H1 for Van Gogh only (SDEdit 0.609, GAN 0.611); for Ukiyo-e the GAN is still more uniform (0.663 against 0.714) [`results/metrics/summary.csv`, `results/headline.json`, `report/sec_results.tex`].

**Controls and secondary checks**
- Seed noise of S2 between three diffusion seeds: mean 0.043 (largest 0.062) for Van Gogh, mean 0.067 (largest 0.089) for Ukiyo-e, so for Ukiyo-e the S2 gap at strength 0.8 (0.930 against 0.915) is within noise [`results/metrics/seed_spread.csv`].
- Neutral prompt (no style words, no negative prompt), strength 0.6, first 16 photos: S2 0.068 and C1 0.467, against S2 0.769 with the style prompt. So the style comes from the prompt, but the control differs in two ways and does not separate style words from the negative prompt [`results/metrics/controls_prompt_guidance.csv`, `reviews/redteam_final.md` finding 1].
- Guidance 3, 7.5, 12 (first 16 photos): S2 0.368, 0.769, 0.891 and C1 0.393, 0.322, 0.288: more guidance moves along roughly the same trade-off.
- GAN training length (Van Gogh S1): 0.482 at 5,000 steps, 0.380 at 20,000, 0.345 at 40,000, 0.381 at 80,000. Ukiyo-e S2 fluctuates (0.931, 0.876, 0.838, 0.930 at 5k, 20k, 40k, 80k). One seed per style, so single snapshots can mislead [`report/sec_results.tex`].
- CLIP-feature KID (lower is closer), Van Gogh: SDEdit 0.0005 at strength 0.6 and 0.0010 at 0.4, GAN 0.0011. It favours SDEdit only at 0.6, where SDEdit keeps much less content; no error bars; Stable Diffusion's text encoder is itself CLIP, so it is not an independent check [`results/metrics/kid.json`].

**Cost** [`results/headline.json`]: the GAN needs about 6.4 hours of training (6.3 for Ukiyo-e) and then about 24 ms per image; SDEdit needs no training and takes about 7.7 s per image (4.2 s at strength 0.3 up to 10.8 s at 0.8).

**What the numbers do not say.** The reports say that to the eye SDEdit at strength 0.6 and above looks more like the named painter, but it keeps much less of the scene. The logs do not say who looked at the figures, so this is a reading you have to confirm yourself. The style metrics (S1, S2) favour the GAN at every strength, so the metrics and the eye disagree, and the report does not name an overall winner. Please look at `results/figures/qualitative_*.png` yourself and decide whether you agree [`report/sec_results.tex` Section 7].

## 7. Known failure cases

Chosen by a rule fixed before looking (the four photos with the lowest C1, the highest H2 and the lowest S2 per method and style; SDEdit at strength 0.6) [`study/failure_notes.md`, `report/sec_results.tex`, `results/failures/`]. Every cause below is a hypothesis; no experiment isolates it.
- **GAN, empty or hazy regions** (fog, calm water, bare sky): invented colour, a yellow-green cast for Van Gogh, a beige wash with vertical strokes for Ukiyo-e.
- **GAN, dense detail** (forest floors, rock piles, waterfalls): noisy, over-textured patches.
- **GAN, dark or framed photos** (star trails, black borders): stay photographic and the border becomes a visible frame.
- **SDEdit, content rewritten**: rock piles become figures, a waterfall becomes a decorative pattern, mountains become Fuji-like peaks.
- **SDEdit, over-dense strokes** in foliage and rocks.
- **SDEdit, barely changed**: bright blue skies, blue-hour city lights and saturated sunsets at strength 0.6.

Other limits: one GAN seed per style; probe near its ceiling for the GAN; 256-pixel photos enlarged to 512 for Stable Diffusion; 64 test photos; the H2 explanation (resize and VAE smoothing) was not isolated [`report/sec_results.tex` Limitations].

## 8. How it was built

The project was built in a Claude Code session under Thousifuddin Shaik's brief; the logs show the assistant wrote the code, ran the jobs and drafted the documents, and a separate read-only reviewer agent checked the plan and the finished material [`AGENTS.md` "What actually happened", `PROGRESS.md`]. There is no front end or demo in the project.

## 9. What is not in the logs

Licences of the datasets and models. Parameter counts of the Stable Diffusion parts, VGG-19 and CLIP. Any data-cleaning step. The download size. What was done by hand. The server logs `logs/gan_*_full.log`, `logs/smoke_*.log`, `logs/nbconvert_quick.log` and `logs/setup.log` (named in `PROGRESS.md`, on the server only).

# qa_prep_v2.md: 20 questions a grader could ask about the code and the choices

Short, correct answers. Each answer points to the exact file and line (lines are in the files of this archive) or to the notebook section. The older 61 questions are in `study/qa_prep.md`. Answer in your own words; these are a check, not a script. Numbers are from `results/headline.json` and `results/metrics/`.

1. **What question does the project answer?** At the same amount of preserved scene, which method (CycleGAN or SDEdit) gives pictures closer to real paintings, and what does each cost? Both are tested on the same 64 photos, two styles. `GOAL.md` section 1; `report/sec_intro.tex` Section 1.

2. **Why CycleGAN and not a paired method such as pix2pix?** There is no photo of the same scene painted by Van Gogh, so the data is unpaired: two folders of images. CycleGAN's round trip (photo to painting and back) replaces the missing answer key. `src/cyclegan.py:140` loads paintings and photos as two separate streams (`it_a`, `it_p`); the round trip is lines 157 to 158.

3. **What does the cycle loss do, and what is its weight?** It is the L1 distance between a photo and its round trip, and the same for a painting; it forces the painting to keep the photo's content. `src/cyclegan.py:161`; weight 10 (`gan_lambda_cycle` in `results/config.json`, used at line 163).

4. **What is the identity loss for?** A painting fed to the photo-to-painting generator should come out unchanged; this keeps colours from drifting. `src/cyclegan.py:162`; weight 5.

5. **Which GAN loss is used, and why not the original?** Least squares: the detective wants real = 1 and fake = 0, the forger wants its fakes scored 1. It gives smoother gradients than the original log loss. `src/cyclegan.py:65` to `72`.

6. **Why an image pool, and why `detach()` before it?** The detective is shown a mix of new and old fakes (pool of 50), which stabilises training. The stored fakes must not keep the generator's computation graph, so they are detached. `src/cyclegan.py:75` to `93` and line 169.

7. **Why is the discriminator a PatchGAN?** It scores every 70×70 patch and returns a 30×30 grid of real/fake scores, which judges texture well (general explanation; the code comments do not give a reason). The discriminator has 2,764,737 parameters. `src/cyclegan.py:41` to `51`; `results/gan_param_counts.json`.

8. **Why does the generator use residual blocks `y = x + f(x)`?** The block only has to learn a small change, and the original passes through, which helps keep the scene. `src/cyclegan.py:11` to `20`; the generator shrinks 256 to 64 pixels, applies 6 blocks, grows back (lines 23 to 40); 7,837,699 parameters.

9. **Why bf16 and why compute the losses in `.float()`?** bf16 is faster and uses less memory, but small differences inside a loss would lose precision, so the losses are computed in float32 (this is the usual reason; the code only shows that it does it). `src/cyclegan.py:154` (autocast) and lines 67, 72, 161 to 162 (`.float()`).

10. **How does training survive a crash?** A checkpoint (networks, optimisers, schedulers, step) is saved every 1,000 steps and training resumes from `last.pt`; the job runs detached. `src/cyclegan.py:127` to `136` and `186` to `191`; `DECISIONS.md` D12.

11. **Walk through `sdedit()` for strength 0.6.** Enlarge the photo to 512, encode to a 64×64×4 latent, run `int(50 × 0.6) = 30` denoising steps starting at noise level 581 (the 30th-from-last of the 50 DDIM levels), noise the latent to that level in one jump, then loop: predict noise twice (negative prompt and style prompt), combine with guidance, take a DDIM step; finally decode and shrink to 256. `src/sdedit.py:64` to `87`; levels from `ddim_timesteps` (22 to 25).

12. **What is the strength?** The fraction of the 50 denoising steps that are run, which sets how much noise covers the photo first. Strength 0 returns the latent unchanged (line 72); higher means less of the photo survives. `src/sdedit.py:70` to `77`.

13. **What does `add_noise` compute?** `z_t = sqrt(a_t)·z0 + sqrt(1 − a_t)·noise`: a mix of the clean latent and random noise, where `a_t` is how much clean signal is left at level `t`. `src/sdedit.py:28` to `30`; `a_t` from `alphas_cumprod` (16 to 19), Stable Diffusion's "scaled linear" schedule.

14. **What is one DDIM step?** Guess the clean latent from the current noisy latent and the predicted noise, then re-noise that guess to the next, lower noise level. It is deterministic. `src/sdedit.py:33` to `38`.

15. **What is classifier-free guidance here, and what is the "other" branch?** The U-Net predicts noise under the style prompt and under a negative prompt; the result is `neg + 7.5·(text − neg)`, which pushes the output toward the style prompt. The second branch is the negative prompt "photograph, photo, realistic, blurry, low quality, text, watermark", not an empty text. `src/sdedit.py:78` to `83` and `88`; `results/prompts_chosen.json`.

16. **Why upsample photos from 256 to 512?** Stable Diffusion 1.5 works best at 512 pixels; the dataset photos are only 256, so they are enlarged (bicubic) and the output is resized back to 256 before scoring. This may cost detail, and is a stated limitation. `src/sdedit.py:67` and `87`; `DECISIONS.md` D6, D22.

17. **How is the style score S1 computed, and why can the GAN score better than real paintings?** For five VGG-19 layers, take the Gram matrix of the output (which features occur together) and measure its squared distance to the average Gram matrix of held-out real paintings; lower is closer. The average painting is not any real painting, so a method that always produces "average style" can beat real ones (GAN 0.381, real Van Gogh paintings 0.590). `src/metrics.py:37` to `55`; `results/metrics/calibration.json`.

18. **How are content preservation and the painting probe measured?** C1 is the cosine similarity of VGG `relu4_2` features of photo and output; C2 is the correlation of blurred Sobel edge maps. The painting probe S2 is a logistic regression on frozen VGG feature summaries (2,944 numbers) trained to tell paintings from photos; its held-out accuracy is 98.8% and 99.2%. `src/metrics.py:83` to `86`, `106` to `111`, `56` to `82`; `results/metrics/probe_validity.json`.

19. **What is the equal-content comparison and why is it fair?** For every photo, pick the SDEdit strength whose C1 is closest to the GAN's (within 0.05), then compare style on those photos with a paired bootstrap (10,000 resamples). It compares a curve with a point at the same content. Photos with no match are dropped (19 for Van Gogh, 26 for Ukiyo-e), so the result covers 45 and 38 photos. `notebook_src/50_eval.nbsrc:128` to `160` (notebook section 8); `PROTOCOL.md`; `results/metrics/equal_content.json`.

20. **Which parts are library code, which were written for the project, and who did what?** Library: PyTorch layers and optimisers, the pretrained Stable Diffusion U-Net, VAE and text encoder, VGG-19 and CLIP weights, image loading. Written for the project: the CycleGAN, the SDEdit loop, the metrics, the comparison. All of it was written with AI coding assistance (Claude Code) under Thousifuddin Shaik's direction. Say honestly what you did by hand. `README.md` section 6; `AGENTS.md` "What actually happened".

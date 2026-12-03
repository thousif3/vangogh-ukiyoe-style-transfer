# Walkthrough: every key algorithm and design decision, in three layers

For each item: **(1) like I'm 12** (one analogy), **(2) the standard explanation** (with the maths in simple terms), **(3) where beginners go wrong**. Each item also names the exact place in the code: the notebook section, and the function in `src/*.py` (the same code appears in the notebook cell marked `%%writefile`). Read `primer.md` first.

---

## A. Data

### A1. Datasets, test photos and validation photos (notebook section 3, `src/data.py`)
- **Like I'm 12.** To judge a cook you need a recipe book they have not seen. The 64 test photos are the "unseen recipes". A few extra recipes (8 validation photos) are used to choose the seasoning (the prompt) so that we do not tune on the exam.
- **Standard.** Van Gogh paintings (400 train, 400 test), Ukiyo-e prints (562 train, 263 test), and landscape photos (6,287 train, 751 test) from the CycleGAN paper. `select_photo_splits` draws 64 test and 8 validation photos with `random.Random(0)`, so the list is identical in every run and for both methods and both styles. Both GANs train on the same photos (`vangogh2photo/trainB`).
- **Mistakes.** Choosing prompts on the test photos (leaks information into the comparison); forgetting that the real *test* paintings (held-out) are the style reference, not the training paintings the GAN saw.

### A2. Augmentation: random crop and flip (`ImageFolderDataset`)
- **12.** Showing the same picture slightly shifted or mirrored so the network learns "a tree is a tree" instead of memorising one picture.
- **Standard.** Resize 256 to 286, random crop 256, random horizontal flip, scale to [-1, 1] (`Normalize(0.5, 0.5)` maps 0..1 to -1..1, matching the generator's `tanh` output range). Course link: image transforms (topic 6).
- **Mistakes.** Augmenting the test images (never do); forgetting that the network works in [-1, 1] but the metrics in [0, 1] (`translate` converts).

---

## B. CycleGAN

### B1. The generator: ResNet with 6 blocks (`ResnetGenerator`, `ResnetBlock`)
- **12.** A photocopier that first shrinks the picture to see the big shapes, then repaints details in 6 small correction rounds, then blows it up again.
- **Standard.** 7 x 7 conv (3 to 64 channels); two stride-2 convolutions (256 to 64 pixels, 64 to 256 channels); 6 residual blocks (`x + f(x)`); two transposed convolutions back up; 7 x 7 conv to 3 channels; `tanh`. Instance normalisation after each conv; reflection padding to avoid border artefacts. 7.8 M parameters (`results/gan_param_counts.json`). The paper uses 9 blocks at 256 px; I use 6 to save time (a stated deviation).
- **Mistakes.** Thinking the network "knows" the style by itself: it only learns from the detective's feedback. Confusing instance norm with batch norm (instance norm normalises each image separately, which suits style transfer).

### B2. The discriminator: PatchGAN (`PatchDiscriminator`)
- **12.** A detective who inspects the picture patch by patch with a magnifying glass instead of glancing at the whole thing.
- **Standard.** Four 4 x 4 convolutions (strides 2, 2, 2, 1) and a final 1-channel conv produce a 30 x 30 map of scores; each score has a 70 x 70 pixel receptive field. Good for texture. Fewer parameters than a full-image classifier.
- **Mistakes.** Thinking it outputs one number (it outputs 900); thinking the 70 x 70 means the input is cropped (it is a receptive field).

### B3. Least-squares adversarial loss (`lsgan_generator_loss`, `lsgan_discriminator_loss`)
- **12.** The detective gets a mark of 1 for calling a real picture real and 0 for calling a fake picture fake, and loses points by the *square* of the mistake. The forger tries to make the detective give its fakes a 1.
- **Standard.** Detective: `0.5 * [(D(real) - 1)^2 + D(fake)^2]`. Forger: `(D(fake) - 1)^2`. Squared error gives gradients even for fakes that are already "on the right side", which stabilises training compared with the log loss.
- **Mistakes.** Using the same function for both networks; forgetting that the forger's update must not change the detective (the code freezes it with `set_requires_grad(..., False)`).

### B4. Cycle-consistency loss (`cyc` in `train`)
- **12.** Translate a sentence from English to French and back: if you get a different sentence, the translation lost the meaning. Same for photo to painting and back.
- **Standard.** `L_cyc = |G_a2p(G_p2a(p)) - p|_1 + |G_p2a(G_a2p(a)) - a|_1` (L1 = mean absolute pixel difference), weight 10. It forces the painting made from a photo to keep enough information to rebuild the photo, so content must be preserved.
- **Mistakes.** Believing it prevents all content changes (it only forces recoverability; a generator can hide the information invisibly in the picture, which is a known CycleGAN weakness); believing it is the style loss (the style comes from the adversarial loss).

### B5. Identity loss (`idt` in `train`)
- **12.** If you give a painting to the painter and ask "paint this in painting style", it should hand the painting back unchanged.
- **Standard.** `L_idt = |G_p2a(a) - a|_1 + |G_a2p(p) - p|_1`, weight 5 (half the cycle weight, as in the paper). Keeps global colour and tint from drifting.
- **Mistakes.** Thinking it is needed for correctness (it is a regulariser); forgetting that a high weight keeps outputs too close to the input.

### B6. Image pool (`ImagePool`)
- **12.** The detective also studies old fakes from a drawer, so the forger cannot win by cycling through the same few tricks.
- **Standard.** Keep 50 past generated images; with probability 0.5 the detective sees an old one (and the new one replaces it). Reduces oscillation.
- **Mistakes.** Using the pool for the forger's update (only the detective uses it).

### B7. Training loop details (`train`)
- **12.** Each round: pick a random photo and a random painting; let the forgers try; give them feedback; let the detectives study; repeat 80,000 times.
- **Standard.** Batch size 1; Adam (lr 0.0002, beta1 0.5); constant learning rate for the first half, linear decay to 0 over the second half; bf16 autocast for speed; the checkpoint (`last.pt`) holds networks, optimisers, schedulers and step so training resumes exactly; snapshots of the painter at 5k, 10k, 20k, 40k, 60k steps let us measure whether more training helps. Two styles train simultaneously on two GPUs as detached processes.
- **Mistakes.** Judging the GAN by the loss value (GAN losses hover; they do not fall like classification loss); evaluating only the last checkpoint and ignoring training length; confusing steps with epochs (80,000 steps with batch 1 is about 200 passes over the 400 Van Gogh paintings but only about 13 passes over the 6,287 photos).

---

## C. Diffusion (SDEdit)

### C1. The noise schedule and forward noising (`alphas_cumprod`, `add_noise`)
- **12.** Cover a photo with a layer of TV static whose thickness depends on t. `a_t` says how much photo shows through.
- **Standard.** `betas` ramp from 0.00085 to 0.012 (in square-root space); `a_t = product of (1 - beta)`. One-jump noising: `z_t = sqrt(a_t) z0 + sqrt(1 - a_t) eps`, `eps ~ N(0, I)`. The check in notebook section 5 verifies that noise added to a zero picture has standard deviation `sqrt(1 - a_t)`.
- **Mistakes.** Thinking noise is added step by step at inference (here it is added once, in one jump, and then removed step by step); mixing up `a_t` (signal) with `beta` (noise added per step).

### C2. DDIM step (`ddim_step`)
- **12.** At each step the model tells you which part of what you see is static. You guess the clean picture underneath, then put back a little less static than before.
- **Standard.** `z0_hat = (z_t - sqrt(1 - a_t) eps_hat) / sqrt(a_t)`, then `z_t' = sqrt(a_t') z0_hat + sqrt(1 - a_t') eps_hat`. Deterministic (no fresh noise injected), 50 evenly spaced steps (981, 961, ..., 1).
- **Mistakes.** Forgetting the first line is just the one-jump noising formula solved for `z0`; thinking DDIM is a different model (it is only a different way to *use* the same trained model).

### C3. Classifier-free guidance (in `sdedit`)
- **12.** Ask the model twice: "what would you paint with no instruction?" and "what would you paint if told: Van Gogh?" Then exaggerate the difference.
- **Standard.** `eps = eps_neg + w (eps_txt - eps_neg)` with w = 7.5. Larger w follows the prompt more but gives less natural or more saturated images. The negative prompt ("photograph, realistic, blurry, ...") replaces the empty text.
- **Mistakes.** Thinking guidance trains anything (it only combines two predictions); changing w and comparing results without noting that content preservation changes too (the guidance sweep in the notebook examines this).

### C4. Latent space and the VAE (`load_sd`, `sdedit`)
- **12.** Instead of editing a huge photo, Stable Diffusion edits a tiny zip file of it and unzips at the end.
- **Standard.** The VAE encoder maps 512 x 512 x 3 to 64 x 64 x 4 (times 0.18215 so latents have about unit scale). All noising and U-Net calls happen there. The decoder maps back. At strength 0, the output is just the encoder-decoder round trip (PSNR about 30 dB on the probe photo, `results/sdedit_sanity.json`).
- **Mistakes.** Thinking the 256 x 256 photo is used directly: it is upsampled to 512 (so the input is slightly blurry, a stated limitation) and the output is downsampled to 256.

### C5. SDEdit strength (`n_run = int(steps * strength)`)
- **12.** How much of the photo you cover with static before repainting. A little static: the photo shows through. A lot: the painter starts almost from scratch.
- **Standard.** With 50 steps and strength 0.6, the loop skips the first 20 of the 50 timesteps (`timesteps[20:]`), so it starts at timestep 581, which is the 30th level counted from the clean end, and runs 30 denoising steps. Strength 0 gives no change; 1 starts from pure noise.
- **Mistakes.** Treating strength as "style amount" only: it also changes the *content* (layout, objects); that is exactly the trade-off the project measures.

### C6. Prompt choice on validation photos (notebook section 7)
- **12.** Try two different instructions on practice photos and keep the one that works better, before taking the exam.
- **Standard.** Two candidates per style; the pre-registered rule was: higher painting-probe score (S2) provided C1 >= 0.5. No candidate reached C1 0.5 (they were about 0.31 to 0.33), so the code fell back to the highest S2, which was not written in advance. This deviation is logged in `PROTOCOL.md`. The chosen prompts, and the negative prompt ("photograph, photo, realistic, blurry, low quality, text, watermark") that is used as the unconditional branch of guidance, are in `results/prompts_chosen.json`.
- **Mistakes.** Re-choosing after seeing test results; using S2, a VGG-based metric, to choose, then claiming a different (CLIP) metric agrees (CLIP scores are only secondary and carry a caveat).

---

## D. Metrics

### D1. Gram matrix distance S1 (`gram`, `mean_gram`, `gram_distance`)
- **12.** Count which colours and textures tend to appear together, ignoring where they are. Two pictures with similar counts look alike in style.
- **Standard.** For a feature map F with C channels over H x W pixels: `G = F F^T / (C H W)` (C x C). For each of 5 VGG layers, `||G - G_ref||^2 / ||G_ref||^2`, averaged; `G_ref` is the mean Gram of 200 held-out real paintings. Lower = closer in style.
- **Mistakes.** Thinking it measures content (it deliberately forgets position); comparing with the *training* paintings (favours the GAN).

### D2. Painting probe S2 (`PaintingProbe`)
- **12.** A very simple judge who has learned to tell paintings from photos.
- **Standard.** Logistic regression on 2,944 pooled VGG features (mean and standard deviation of each channel in 5 layers), trained on training paintings vs photos; accuracy on held-out data is reported (`results/metrics/probe_validity.json`) as a validity check. `p = sigmoid(w x + b)`.
- **Mistakes.** Reading S2 as "quality" (it measures painting-ness, not beauty); forgetting that it is trained on the GAN's own training paintings (so it may reward what the GAN learned) - another reason several metrics are used.

### D3. Content C1 and C2 (`content_cosine`, `edge_correlation`)
- **12.** C1: do the two pictures "describe" the same scene to a recognition network? C2: do the outlines line up?
- **Standard.** C1 = cosine similarity of VGG relu4_2 feature maps (1 = identical). C2 = Pearson correlation of Sobel edge-magnitude maps after Gaussian blur (sigma 2), so brush strokes do not dominate. Course links: gradients, filtering, smoothing, edge detection.
- **Mistakes.** Expecting 1.0 for good stylisation (some content must change to add a style); using SSIM or pixel error, which punish the style itself.

### D4. Coherence proxies H1, H2 (`style_uniformity`, `high_frequency_ratio`)
- **12.** H1: does the top-left corner have the same painting style as the bottom-right? H2: how much of the picture is fine grain, like sand or TV noise?
- **Standard.** H1 = mean pairwise relative Gram distance between the four quarters of the relu3_1 map. H2 = fraction of Fourier power above 0.25 cycles/pixel (Hann-windowed, DC removed). Both are proxies and are read relative to real paintings and photos (calibration in `results/metrics/calibration.json`).
- **Mistakes.** Reading H2 in one direction only: real paintings have more fine detail than photos (so more detail is not bad), yet an output with the highest H2 of the set is often over-textured (so the failure rule picks it). Read H2 against the real rows; presenting H1 and H2 as measuring "coherence" without the caveat is the mistake.

### D5. Sanity tests and calibration (notebook section 6)
- **12.** Before trusting a ruler, measure something whose length you already know.
- **Standard.** Identity gives C1 = C2 = 1; a different photo scores lower; real paintings score lower S1 and higher S2 than photos; noise raises H2. If any test fails the notebook stops.
- **Mistakes.** Skipping this and reporting a metric that secretly rewards blur.

---

## E. The comparison

### E1. Equal-content comparison and bootstrap (notebook section 8)
- **12.** Compare two runners only after matching their weight class: find, for each photo, the diffusion setting that keeps as much of the photo as the GAN did, then compare their style.
- **Standard.** For each photo choose the strength with |C1_sd - C1_gan| smallest (excluded if > 0.05); compute the paired difference of S1 and S2 per photo; bootstrap the mean over photos (10,000 resamples) for a 95 percent interval. Declared before the results (`PROTOCOL.md`).
- **Mistakes.** Choosing the best strength after seeing which wins; saying "significant" when the interval contains 0; forgetting that only one GAN seed was trained.

### E2. Fairness limits you must be able to state
- The GAN learns from 400 or 562 example paintings and trains for 80,000 steps on one GPU; Stable Diffusion was pretrained on billions of images and names the artist in the prompt. The "same style transfer" is therefore asymmetric.
- One GAN training seed per style; seeds only for diffusion (on 16 photos).
- 256 px originals upsampled to 512 for diffusion.
- The probe and the Gram reference are VGG-based and the GAN trained on paintings of the same set; CLIP scores may favour diffusion. That is why neither family is used alone.

---

## F. Engineering decisions (good to explain in the oral)

- **Why a notebook that writes `src/` files?** Training takes hours and must survive a closed browser, so the training and sweep code is written by notebook cells (`%%writefile`) and launched as detached processes; the notebook shows the exact same code.
- **Why resumable?** `last.pt` and "skip if the output exists" make every long job restartable; the Project 3 postmortem recommended this.
- **Why sanity tests and protocol before results?** To avoid fooling myself: every metric was checked on cases with known answers, and the comparison rules were fixed before looking.
- **Which parts are library code?** PyTorch layers and optimisers; the Stable Diffusion U-Net, VAE and text encoder and their weights (`diffusers`, `transformers`); VGG-19 and CLIP weights; image reading. **My code:** the CycleGAN networks' wiring, losses, pool and training loop; the noise schedule, timesteps, noising, DDIM step, guidance and the SDEdit loop; all metrics and the probe; the comparison and bootstrap.

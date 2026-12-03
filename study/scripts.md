# Spoken scripts: a 30-second and a 2-minute version of every component

Read each aloud twice. The 30-second version is what you say if the instructor interrupts with "what does this part do?". The 2-minute version is for when they say "walk me through it". Numbers are not in these scripts on purpose; the results script at the end is filled from `results/headline.json` (see `qa_prep.md` for the current numbers).

---

## 1. The project in one breath

**30 s.** "I turn landscape photos into Van Gogh and Ukiyo-e style paintings in two ways. First a CycleGAN that I implemented and trained myself on example paintings. Second SDEdit on Stable Diffusion, where the photo is partly covered with noise and then cleaned up under a style prompt. Then I compare them on style quality, content preservation and coherence. The diffusion method has a strength knob, so I compare the GAN with the whole trade-off curve and at equal content preservation, with the protocol fixed before I saw results."

**2 min.** Add: why two styles (very different looks: swirling strokes versus flat colour and outlines, so conclusions do not depend on one style); why the same 64 test photos for everything; what is my code (CycleGAN losses and loop, the SDEdit noising/DDIM/guidance loop, all metrics, the comparison) and what is library code (PyTorch layers, the Stable Diffusion U-Net/VAE/text encoder weights, VGG and CLIP weights); the asymmetry (the GAN learns from example paintings, diffusion learns the style from a name and from billions of pretraining images); and the plan: the notebook trains, generates, scores, compares, and shows failures.

## 2. Data and splits

**30 s.** "Landscape photos and paintings from the CycleGAN datasets. 64 test photos drawn with a fixed seed, 8 separate validation photos for choosing prompts, real held-out paintings as the style reference. Training images get a random crop and flip."

**2 min.** Explain each dataset size, why test and validation are disjoint, why the held-out paintings (not the training paintings) are the reference, and what the augmentation does and why the network works in [-1, 1] while metrics work in [0, 1].

## 3. CycleGAN idea

**30 s.** "Two painters: one turns a photo into a painting, the other turns a painting into a photo. Two detectives judge whether pictures look like real paintings or real photos. A photo that goes there and back must return unchanged, which keeps the scene intact."

**2 min.** Forger and detective; why paired data is missing; cycle consistency as the substitute for the answer key; identity loss for colour; PatchGAN scoring 70 by 70 patches; the weakness: the cycle only forces recoverability, so information can be hidden.

## 4. The three CycleGAN losses

**30 s.** "Adversarial: least-squares, detective wants 1 for real and 0 for fake, forger wants 1 for its fakes. Cycle: L1 distance between photo and its round trip, weight 10. Identity: a painting fed to the painter should stay unchanged, weight 5."

**2 min.** Write the formulas on paper from memory: `0.5[(D(real)-1)^2 + D(fake)^2]`, `(D(fake)-1)^2`, `|G_a2p(G_p2a(p)) - p|_1`, `|G_p2a(a) - a|_1`. Say why squared error is steadier than the log loss, what L1 means, and what happens if the cycle weight is too high (outputs stay too close to the input) or too low (the content drifts).

## 5. The generator and discriminator

**30 s.** "The generator shrinks the image twice, applies six residual blocks that each add a correction, and grows it back; instance norm and a tanh output in [-1, 1]. The discriminator is a PatchGAN: a convolutional stack that outputs a 30 by 30 map of real/fake scores."

**2 min.** Walk the shapes: 256 to 64 spatially, 64 to 256 channels; what a residual block is; why instance norm; why reflection padding; why a patch discriminator suits texture; parameter counts; what I changed from the paper (6 blocks instead of 9) and why (time).

## 6. Training loop

**30 s.** "Each step: draw one painting and one photo, update the painters with adversarial plus 10 times cycle plus 5 times identity loss, then update the detectives on real images and on fakes from a pool of past fakes. Adam, learning rate 0.0002, constant then linearly decayed, bf16, checkpoints so that it resumes."

**2 min.** Order of operations and why the detectives are frozen during the painter update; the image pool; why snapshots; what a drop in the browser session does (nothing, because training is a detached process that resumes from `last.pt`); two styles on two GPUs; why the loss curves hover rather than fall.

## 7. SDEdit

**30 s.** "Encode the photo with the VAE, add noise up to a level set by the strength, then denoise with the U-Net under a style prompt using DDIM and classifier-free guidance, decode. Low strength keeps the photo, high strength repaints."

**2 min.** The formulas: `z_t = sqrt(a_t) z0 + sqrt(1 - a_t) eps`; `z0_hat = (z_t - sqrt(1 - a_t) eps_hat)/sqrt(a_t)`; `z_t' = sqrt(a_t') z0_hat + sqrt(1 - a_t') eps_hat`; `eps = eps_neg + w(eps_txt - eps_neg)`. Explain latents, the 50 timesteps, why strength times 50 steps are run, why the output is the VAE round trip at strength 0 (and the sanity check), what the negative prompt does.

## 8. The metrics

**30 s.** "Style: Gram distance to real paintings and a painting-vs-photo probe. Content: VGG feature similarity and Sobel edge correlation. Coherence: style uniformity across quarters and fine-detail energy, read against real paintings."

**2 min.** For each metric: the one-sentence meaning, the formula in words, the direction (lower or higher is better), the sanity test, the known weakness (probe trained on GAN training paintings, CLIP circularity, coherence proxies unvalidated). Say why FID was not used (64 images are too few).

## 9. The comparison method

**30 s.** "For each photo I pick the diffusion strength whose content score matches the GAN's, then compare style on the same photos with a paired bootstrap confidence interval. The rule was written before any results."

**2 min.** Why equal content is necessary (a method that changes nothing has perfect content; one that repaints everything has perfect style); how the match works (closest C1 within 0.05, excluded otherwise, counts reported); what the bootstrap does; why the whole curve is also shown; why training snapshots, seeds, the neutral prompt and the guidance sweep were added as controls.

## 10. Honest limits

**30 s.** "One GAN seed per style; asymmetric supervision; 256 pixel originals upsampled for diffusion; proxy metrics for coherence; the style names in prompts favour diffusion on CLIP-type scores."

**2 min.** For each limit say what it could change in the conclusion and what I did about it (snapshots, controls, calibration, caveats). End with what I would do next: more GAN seeds, longer training, and a second dataset.

## 11. The results script

**30 s.** "At equal content preservation the GAN was closer to real paintings than SDEdit on both of my pre-registered style metrics, for both styles, and the intervals exclude zero. But the CLIP-based score and my own look at the pictures favour SDEdit from strength 0.6, which also rewrites the scene. So I do not claim an overall winner."

**2 min.** "I compared the GAN with the diffusion strength whose content score matched the GAN's per photo. For Van Gogh the Gram distance of SDEdit minus the GAN was +0.289, 95 percent interval +0.256 to +0.325; for Ukiyo-e +0.221, interval +0.130 to +0.312. The painting probe differs by about -0.788 for both. The GAN keeps a content score of 0.558; the matching diffusion strength is about 0.40. 19 Van Gogh and 26 Ukiyo-e photos had no match and are left out. Training longer than about 20,000 steps changed little. The diffusion method costs about 7.7 seconds per image; the GAN took about 6.4 hours to train and about 24 milliseconds per image afterwards. In the pictures, SDEdit from strength 0.6 looks more like the painter but invents content, and the CLIP score agrees with that, so the answer depends on how style is measured."

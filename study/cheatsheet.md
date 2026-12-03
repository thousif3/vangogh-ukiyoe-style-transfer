# Cheat sheet: the whole pipeline on one page

**Goal.** Photos of landscapes to Van Gogh and Ukiyo-e paintings, with (A) a CycleGAN I trained and (B) SDEdit on Stable Diffusion 1.5; compare style quality, content preservation, coherence.

```
photos (6,287 train / 64 test + 8 validation)        paintings (Van Gogh 400, Ukiyo-e 562)
        |                                                   |
        +---------------------+-----------------------------+
                              |
        A. CycleGAN (sec. 4)  |  B. SDEdit (sec. 5)
   G_p2a photo->painting      |  VAE encode  z0 = E(photo at 512)
   G_a2p painting->photo      |  add noise   z_t = sqrt(a_t) z0 + sqrt(1-a_t) eps     (strength s)
   D_a, D_p PatchGAN          |  loop: eps = eps_neg + 7.5 (eps_txt - eps_neg)         (guidance)
   loss = adv + 10 cycle      |        z <- DDIM step (z0_hat, then re-noise to t')
          + 5 identity        |  VAE decode, resize to 256
   80,000 steps, bf16         |  strengths 0.3 .. 0.8, seeds 0/1/2, prompts chosen on validation
                              |
              both write 256x256 PNGs for the same 64 test photos
                              |
        Metrics (sec. 6)  sanity tests + calibration on real paintings / photos
        style:    S1 Gram distance (lower)   S2 painting probe (higher)
        content:  C1 VGG relu4_2 cosine      C2 Sobel edge correlation
        coherence H1 quarter-to-quarter Gram distance   H2 fine-detail energy (read vs real)
        secondary (appendix): CLIP style prob, CLIP-KID, CLIP image sim (circularity caveat)
                              |
        Evaluation (sec. 8): table, trade-off curve, GAN snapshots, seed/neutral/guidance controls,
        equal-content comparison with paired bootstrap (rule fixed in PROTOCOL.md before results)
                              |
        Failures (sec. 9): rule-chosen cases
```

**Formulas to know by heart**
- Detective: `0.5[(D(real)-1)^2 + D(fake)^2]`; forger: `(D(fake)-1)^2`.
- Cycle: `|G_a2p(G_p2a(p)) - p|_1` (weight 10). Identity: `|G_p2a(a) - a|_1` (weight 5).
- Noising: `z_t = sqrt(a_t) z0 + sqrt(1-a_t) eps`. DDIM: `z0_hat = (z_t - sqrt(1-a_t) eps_hat)/sqrt(a_t)`; `z_t' = sqrt(a_t') z0_hat + sqrt(1-a_t') eps_hat`.
- Guidance: `eps = eps_neg + w (eps_txt - eps_neg)`, w = 7.5. Steps run = `int(50 * strength)`.
- Gram: `G = F F^T/(C H W)`; S1 = mean over 5 layers of `||G - G_ref||^2/||G_ref||^2`.

**Settings.** 256 px; ResNet generator with 6 blocks (7.8 M parameters); 70 x 70 PatchGAN; Adam lr 2e-4, beta1 0.5, constant then linear decay; image pool 50; batch 1; snapshots 5k, 10k, 20k, 40k, 60k, final 80k; SD 1.5 fp16, 50 DDIM steps, guidance 7.5, strengths 0.3 to 0.8; 64 test photos, 8 validation photos; seeds 1 and 2 on 16 photos.

**Mine vs library.** Mine: GAN wiring, losses, pool, training loop; schedule, noising, DDIM, guidance, SDEdit loop; every metric, probe, comparison, bootstrap. Library: PyTorch layers/optimisers; SD U-Net, VAE, text encoder weights; VGG-19, CLIP weights; image I/O.

**The five honest limits.** (1) one GAN seed per style; (2) GAN learns from examples, diffusion from a text name plus billions of pretraining images; (3) 256 px photos upsampled to 512 for diffusion; (4) H1 and H2 are proxies, read against real paintings; (5) CLIP scores may favour diffusion.

**Where things are.** Notebook `final_project.ipynb`; code `src/`; results `results/` (numbers `results/metrics/`, figures `results/figures/`); report `report/report.pdf` (same as `main.pdf`); slides `slides/final_slides.pptx`; protocol `PROTOCOL.md`; decisions `DECISIONS.md`.

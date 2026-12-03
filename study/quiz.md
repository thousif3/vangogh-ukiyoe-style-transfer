# Strict-tutor quiz: 5 questions per topic, easy to hard

How to use it: cover the answer key, answer each question out loud or on paper without looking at the code, then check. A topic is "passed" when you get questions 1 to 4 right and can say at least the main idea of question 5. If you miss one, the key says what to review (file or notebook section). Do all topics at least twice before the presentation; finish by Nov 26 (the comprehension step in `PLAN.md`).

---

## Topic 1: Images and data

1. What numbers make up one pixel of a colour image, and in what range are they usually stored?
2. Why does the notebook scale images to [-1, 1] for the GAN but to [0, 1] for the metrics?
3. Why are 64 test photos and 8 validation photos drawn with a fixed seed and written to a file?
4. Why are the held-out `testA` paintings, not the `trainA` paintings, the style reference for the metrics?
5. The dataset photos are 256 x 256 but Stable Diffusion works at 512 x 512. What did you do, what is the cost of it, and how did you keep the comparison fair?

## Topic 2: GAN and CycleGAN ideas

1. In one sentence each: what do the generator and the discriminator do?
2. Why can we not simply train a network to map each photo to "its" Van Gogh painting?
3. What is the cycle-consistency check and what failure does it prevent?
4. Why does CycleGAN need two generators and two discriminators?
5. Name one weakness of the cycle loss, and explain why it can still allow content to be changed.

## Topic 3: The CycleGAN losses and training

1. Write the discriminator's least-squares loss and the generator's adversarial loss.
2. What are the weights of the cycle and identity losses in this project, and which is larger?
3. What does the image pool do, and which network uses it?
4. What does `set_requires_grad([D_a, D_p], False)` do in the training step and why is it needed?
5. The loss curves hover instead of falling. Is the training broken? What would you look at instead? How do the snapshots at 5k, 10k, 20k, 40k, 60k and 80k steps help?

## Topic 4: Diffusion basics

1. Describe diffusion as a film: what is added in the forward direction and what does the network learn?
2. What is `a_t` (alpha-bar) and what are its values near t = 0 and t = 999?
3. Write the one-jump noising formula and say what each term does.
4. What does the U-Net predict, and how do you get a guess of the clean latent from it?
5. Why does Stable Diffusion work in a latent space, and which part of the course's "GAN, VAE, diffusion" list provides the compression?

## Topic 5: SDEdit, strength and guidance

1. What does strength 0.6 mean in numbers with 50 steps?
2. What does the output look like at strength 0, and why does the notebook check that?
3. Write the guidance formula. What happens if w is 1? If w is 12?
4. Why is the negative prompt "photograph, photo, realistic, blurry, ..." used, and what does the neutral-prompt control show?
5. Strength changes both style and content. Explain why that makes it wrong to compare the GAN with one arbitrary strength, and what the project does instead.

## Topic 6: Metrics

1. What does the Gram matrix record and what does it deliberately ignore?
2. What is the painting probe, how is it trained, and how do you know it is a valid judge?
3. Which metric(s) measure content preservation, and why are pixel error and SSIM a poor choice here?
4. What do H1 and H2 measure, why are they only proxies, and how do you read them correctly?
5. Why is CLIP only a secondary metric, and why was FID not used?

## Topic 7: Comparison and statistics

1. What is the equal-content rule, step by step?
2. Why was the rule written down before the results were produced?
3. What does a paired bootstrap interval tell you and what does it not tell you?
4. If the interval for `SDEdit minus GAN` on S2 is entirely above 0, what can you conclude and what can you not conclude (think about GAN seeds and prompts)?
5. List three threats to the fairness of the comparison and say what the project did about each.

## Topic 8: Engineering, honesty and ethics

1. Which parts of the project are your code and which are library code?
2. How does a closed browser tab not kill the training, and how does a dropped job resume?
3. Name two sanity tests the metrics passed before use.
4. What would you say to the instructor if asked "isn't diffusion style transfer just a prompt?" and which experiment answers it?
5. Give two limitations you consider most important and one ethical consideration about style imitation.

---

# Answer key and what to review

## Topic 1
1. Three numbers: red, green, blue, 0 to 255 (or the same divided by 255). *Review:* primer section 1.
2. The generator ends with `tanh`, whose output is in [-1, 1], so the data is scaled to match; the metrics (VGG, CLIP, Fourier) expect [0, 1] images and are normalised internally. `translate()` converts. *Review:* walkthrough A2.
3. So that every method and style is evaluated on exactly the same photos and the list is reproducible; the validation set is separate so prompts are not tuned on test data. *Review:* walkthrough A1.
4. The GAN trained on `trainA`; using them would favour the GAN. Held-out paintings are fair to both. *Review:* PROTOCOL.md.
5. The photo is upsampled (bicubic) to 512 for diffusion, which makes the input a bit blurry (a stated limitation); outputs are downsampled with the same antialiased resize to 256 and all metrics run at 256 on 8-bit PNG files for both methods. *Review:* walkthrough C4.

## Topic 2
1. The generator makes fake pictures; the discriminator judges real versus fake. Both improve through the contest.
2. There are no paired examples; nobody painted my photos. Unpaired data needs a different training signal.
3. Translate photo to painting and back; the result must equal the original. It prevents the generator from producing an unrelated painting, since an unrelated picture could not be turned back into the photo.
4. One generator per direction (the second makes the round trip possible) and one discriminator per target domain (paintings and photos).
5. The cycle loss only enforces recoverability, so the generator can hide information in tiny patterns (steganography); content can also change in ways the reverse generator can undo. It is also not the style loss. *Review:* walkthrough B4.

## Topic 3
1. D: `0.5[(D(real)-1)^2 + D(fake)^2]`; G: `(D(fake)-1)^2`.
2. Cycle 10, identity 5; cycle is larger.
3. It stores the last 50 fakes and gives the discriminator a mix of old and new fakes; only the discriminators use it.
4. It stops gradients from the generator step from updating the discriminators (and saves compute); the discriminators are updated in their own step.
5. Not broken; GAN losses are a contest. Look at generated images, metrics and the snapshot curves (`gan_training_length.png`); if scores still change at the last snapshot, the GAN is under-trained. *Review:* walkthrough B7.

## Topic 4
1. Forward: add noise step by step until only static remains; the network learns to predict the noise so it can be removed step by step.
2. `a_t` is the fraction of clean signal left at level t: about 0.999 at t = 0 and about 0.005 at t = 999.
3. `z_t = sqrt(a_t) z0 + sqrt(1-a_t) eps`: shrink the clean latent and add noise scaled so the total variance stays right.
4. It predicts the noise `eps_hat`; `z0_hat = (z_t - sqrt(1-a_t) eps_hat)/sqrt(a_t)`.
5. Cheaper (64 x 64 x 4 instead of 512 x 512 x 3); the VAE does the compression. *Review:* walkthrough C1, C4.

## Topic 5
1. `int(50 * 0.6) = 30` denoising steps, starting at timestep 581, which is the 30th level counted from the clean end (the loop skips the first 20 of the 50 timesteps).
2. Nearly identical to the input (the VAE round trip, PSNR about 30 dB on the probe photo). It verifies that the encode and decode path is right before noise is involved.
3. `eps = eps_neg + w (eps_txt - eps_neg)`. w = 1 is plain text conditioning (weak effect); w = 12 follows the prompt strongly (can look oversaturated or distorted). *Review:* walkthrough C3.
4. It steers away from photographic looks; the neutral-prompt control shows how much of the change comes from the style words and how much from the noise-and-denoise process.
5. Higher strength gives more style and less content, so any single strength is an arbitrary point on a curve. The project compares against the whole curve and at matched content.

## Topic 6
1. It records which feature channels fire together (texture and colour statistics) and ignores where; it describes style, not layout.
2. Logistic regression on pooled VGG features trained on real paintings vs photos from the training folders; held-out accuracy (`probe_validity.json`) shows it separates paintings from photos on unseen images.
3. C1 (VGG relu4_2 similarity) and C2 (blurred Sobel edge correlation). Pixel error and SSIM penalise brush strokes, which are the style itself.
4. H1: style similarity across the four quarters; H2: share of fine-detail energy. Proxies because real paintings are also uneven and detailed; read relative to the real-painting and real-photo rows (`calibration.json`).
5. CLIP is also inside Stable Diffusion (text encoder), so it may favour diffusion; FID needs thousands of images and there are only 64.

## Topic 7
1. For each photo pick the strength whose C1 is closest to the GAN's C1 (within 0.05, else exclude the photo), compare S1 and S2 on the pairs, bootstrap the mean over photos.
2. To avoid choosing the comparison that favours a result.
3. How much the mean difference would vary with a different sample of 64 photos; not the variability of GAN training, prompts or other settings.
4. Conclude: on these photos and this GAN run, at matched content, SDEdit's paintings are more painting-like by S2. Not: that diffusion is better in general, since there is one GAN seed per style, a prompt choice, and asymmetric supervision.
5. Three of: under-trained GAN (snapshots, longer training), prompt tuning (validation photos, frozen), metric circularity (VGG primary, CLIP secondary), resolution mismatch (same resize for both), choice of reference (held-out paintings), cherry-picked images (fixed list, rule-based failures), seeds (3 seeds on 16 photos). *Review:* walkthrough E1, E2.

## Topic 8
1. Mine: GAN wiring, losses, pool, loop; noise schedule, noising, DDIM, guidance, SDEdit loop; all metrics, probe, comparison, bootstrap. Library: PyTorch layers, SD U-Net/VAE/text encoder, VGG/CLIP weights, image I/O.
2. Training runs as a detached process (`launch_detached`), checkpoints in `last.pt`; restarting the cell resumes. *Review:* walkthrough F.
3. Any two of: identity gives C1 = C2 = 1; different photo scores lower; real paintings score better than photos; noise raises H2.
4. The neutral-prompt control and the guidance sweep: without style words the output is not painting-like by the metrics, so the style comes from the prompt together with the process; and the equal-content comparison measures them at the same content.
5. E.g. one GAN seed per style, asymmetric supervision, proxy coherence metrics, upsampled inputs. Ethics: style imitation, the artists are public domain, generated images should be labelled, no living artist is imitated.

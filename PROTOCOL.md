# PROTOCOL.md: evaluation protocol fixed BEFORE any result was produced

Written Nov 22, 2026. At this time no GAN output and no SDEdit output exists. Any later change is listed at the bottom with the reason and the date.

## Inputs and preprocessing
- Photos: `vangogh2photo/testB` (256 x 256 originals). Test set = 64 photos drawn with `random.Random(0).sample` from the sorted file list. Validation set = the next 8 draws (disjoint), used only to choose prompts and to sanity check code.
- GAN: input is the 256 x 256 photo scaled to [-1, 1]. SDEdit: the same photo is upsampled to 512 x 512 (bicubic) because the dataset has no larger originals; outputs are downsampled to 256 x 256 with the same antialiased bicubic resize used everywhere. All metrics are computed on 256 x 256 images in [0, 1].
- Real reference sets: held-out `testA` paintings of each style (Van Gogh, Ukiyo-e). The GAN trained on `trainA`; using `testA` removes that advantage. Real-photo reference: `vangogh2photo/testB` photos that are not in the 64 test photos.

## Prompts (chosen on the 8 validation photos, then frozen)
Two candidate prompts per style are written in the notebook before they are tried. Selection rule: the candidate with the higher mean painting-probe score on the validation photos at strength 0.6, provided its content score C1 is at least 0.5. After freezing, prompts are not changed.

## Metrics (primary, two per axis)
- Style: (S1) Gram distance: VGG-19 relu1_1 to relu5_1, relative Frobenius distance to the mean Gram matrix of held-out real paintings (lower is closer). (S2) Painting probe: logistic regression on frozen VGG-19 pooled features, trained on painting vs photo training images; probability of "painting" (higher is more painting-like). Its accuracy on held-out testA vs testB is reported as a validity check.
- Content: (C1) VGG-19 relu4_2 feature cosine similarity between the input photo and the output; this is the single metric used for the equal-content rule. (C2) Sobel edge-map correlation after Gaussian blur.
- Coherence: (H1) style uniformity (distance between the Gram matrices of the four image quadrants, lower is more uniform); (H2) high-frequency energy ratio. Both are calibrated by computing them on real paintings and real photos and are interpreted relative to those values, never as absolute good or bad.

Secondary metrics (appendix, not used in headline claims): CLIP ViT-B/32 painting-vs-photo probability with prompts that differ from the SDEdit prompts; CLIP-feature KID against the real paintings; CLIP image-to-image similarity. Caveat: Stable Diffusion's text encoder is also a CLIP model (ViT-L/14), so CLIP-based style scores may favour SDEdit.

## Equal-content comparison rule (declared in advance)
For each test photo and style, take the SDEdit strength whose C1 score is closest to the GAN's C1 score on the same photo. Compare S1 and S2 between the two methods with a paired bootstrap (10,000 resamples over the photos, 95 percent interval). If no strength lies within 0.05 of the GAN's C1 for a photo, that photo is excluded from this comparison and the number excluded is reported.

## Other fixed rules
- GAN: one seed; snapshots at 5k, 10k, 20k, 40k steps and the last step are all evaluated, so the effect of training length is reported.
- SDEdit: strengths 0.3 to 0.8; seed 0 on all 64 photos; seeds 1 and 2 on the first 16 photos; prompt-only control: neutral prompt at strength 0.6 and a guidance sweep (3, 7.5, 12).
- Failure cases are selected by rules fixed here: lowest C1, highest H2 and lowest S2 per method.

## Changes after this file was written
- Nov 22, 15:25 (after the prompt-selection cell, before any test result was looked at): the rule required content C1 of at least 0.5 at strength 0.6 on the validation photos. No candidate reached it (C1 was about 0.31 to 0.33 for all four candidates, so the absolute C1 scale of real SDEdit outputs at strength 0.6 is lower than I assumed). The code then fell back to "highest S2 among all candidates", a fallback that was not written in advance. The result: the short plain prompt won for both styles (Van Gogh S2 0.955 vs 0.659; Ukiyo-e S2 0.960 vs 0.943). The numbers are in `results/metrics/prompt_selection.json`. Because the fallback only affects which of two prompts was used and the long prompt is not worse on content (C1 0.327 vs 0.312, a small difference), I kept it; the report states this deviation. The 0.05 matching tolerance of the equal-content rule is on the same C1 scale and is kept as declared.

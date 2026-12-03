# GOAL.md

Written Nov 22, 2026, after reading `Final_project.pdf`, `CSCI-B-657-Computer-Vision.pdf` and every document in the Project 3 folder (the workspace folder is called `completed/`, not `p3`; see DECISIONS.md D1).

## 1. The goal in my own words

Finish the CSCI-B 657 final project end to end before Nov 30, 2026, 11:59 PM Indy time. The course asks for one topic done well, so I chose **Topic 1, basic level: style transfer with a GAN and then with a diffusion model, followed by a comparison of style quality, content preservation and image coherence.**

The project turns photographs of landscapes into two painting styles (Van Gogh and Ukiyo-e). The GAN is a CycleGAN that I write and train myself. The diffusion method is SDEdit on top of Stable Diffusion 1.5: add noise to the photo, then remove it while a text prompt describes the style. My own code for both algorithms is in one notebook. The twist is a controlled comparison. The diffusion method has a "strength" knob that trades content for style, so I compare the GAN with the whole trade-off curve and not with one arbitrary setting, and I also compare the two at equal content preservation.

Deliverables: one executed notebook (`final_project.ipynb`), a 4 to 6 page LaTeX report as PDF, an editable PowerPoint (12 to 15 slides, speaker notes), a study kit so that I can explain every part in the oral check, and a zip archive with a very clear README. Submitting on Canvas is my job and nothing is submitted by the agents.

## 2. What "done" means

Done means the QA gate in Step 9 of the brief passes:

- the project meets Topic 1 basic as written (GAN style transfer, the same transfer with diffusion, a comparison of style quality, content preservation and coherence);
- the notebook restarts and runs end to end, `QUICK_RUN` works, and every code cell has a plain-English note above it;
- every number, table and figure in the report and slides matches a file in `results/` produced by my own code;
- `report.pdf` compiles, is brief, has no placeholders and covers failure cases;
- the `.pptx` covers overview, methodology, experiments, results and personal takeaways, fits 20 minutes and has speaker notes on every slide;
- the study kit matches the actual code;
- nothing was written into the Project 3 folder or mixed with its files;
- the archive opens and holds everything listed, and `MANIFEST.md` and `cleanup.sh` exist (`cleanup.sh` is not run).

## 3. The five strongest lessons from Project 3 (and how they change this project)

Source: `completed/POSTMORTEM.md`, `completed/TEST_AND_VERIFICATION.md`, `completed/report.pdf`.

1. **Run everything where the grader looks, on the hub, from day one** (POSTMORTEM 3.2). All compute here runs on the university GPU server, and the notebook is executed there so its outputs are visible to the professor. Nothing heavy runs on the laptop.
2. **Smoke-test every configuration on tiny data before the long run** (POSTMORTEM 2, 3.1). A 1-epoch, 2,000-image test found a real bug in Project 3. Here a `QUICK_RUN` path (tiny subsets, a few hundred GAN steps, few diffusion steps) exercises every cell first, and each long run starts only after it passes.
3. **Let code write every number into the document and compare each metric with a sanity value** (POSTMORTEM 3.1, 3.7, lesson 4). The FLOPs bug looked plausible and was wrong. Here a script turns `results/*.json` into LaTeX macros (a missing value prints `??`), and every metric has a hand-checkable sanity test (for example identity input gives content score 1.0).
4. **Make long jobs resumable and design measurements for a shared, noisy GPU** (POSTMORTEM 3.3, 3.6). The GAN trainer saves checkpoints and resumes; every result file records the GPU, its load and the runtime; training is launched detached so a dropped login does not kill it.
5. **Separate "measured" from "explained", and have an independent reviewer attack the draft** (POSTMORTEM 3.8, lesson 7). Causal sentences such as "the GAN fails because of X" are labelled hypotheses unless an experiment isolates them. A Red-Team Reviewer reads plan, report and slides before they are accepted.

A sixth practical lesson also shapes the workflow: moving files between the laptop and the hub by hand was slow and error-prone (POSTMORTEM 3.4). This time a small local bridge moves files programmatically, and checksums verify them (DECISIONS.md D3). The hub has no TeX, so the report is compiled on the laptop (POSTMORTEM 3.5).

## 4. Course concepts this project builds on

From the topic list in `CSCI-B-657-Computer-Vision.pdf` (the numbers are the syllabus topics):

| Syllabus topic | Where it appears in this project |
|---|---|
| 3. Image formation (photometric, digital camera) | Images are 8-bit RGB arrays in [0,255], rescaled to [-1,1] for the networks; colour shifts and exposure changes are a GAN failure type |
| 4. Image processing (sampling, filtering, smoothing, edge detection) | Content preservation is measured partly with classical tools: Gaussian blur and Sobel edge maps; resizing and the aliasing it causes |
| 5. Local image features (image gradient) | The Sobel gradient magnitude is the edge map used in the content score |
| 6. Image transform (scaling, warping) | Random crops, flips and resizes used as data augmentation |
| 7. Deep neural networks (forward/backward propagation, optimisation, building blocks) | Generator and discriminator are convolutional networks trained with Adam; residual blocks, normalisation layers, up- and down-sampling |
| 8. Image classification (milestone models) | ResNet blocks form the CycleGAN generator; a pretrained VGG-19 supplies features for the style and content scores |
| 11. Computer vision in the era of LLMs (CLIP) | CLIP image and text embeddings are used to score "painting-ness", style match to the prompt and content similarity; the diffusion model conditions on a CLIP text encoder |
| 12. Generative AI (GAN, VAE, diffusion) | The whole project: CycleGAN (GAN), the VAE inside Stable Diffusion (latent space), and the diffusion denoising process |
| Learning outcome 3 (ethical and societal implications) | The report discusses style mimicry; both styles are from public-domain artists and no living artist is imitated |
| Learning outcome 4 (communicating algorithm design and justifying choices) | Plain-language notebook, report, slides and study kit |

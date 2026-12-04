# Painting our world in Van Gogh and Ukiyo-e

Style transfer with a CycleGAN and with diffusion (SDEdit). CSCI-B 657 Computer Vision, final project, by Thousifuddin Shaik, November 2026.

Landscape photographs are turned into two painting styles, Van Gogh and Ukiyo-e, in two ways:

* **CycleGAN**, trained for this project from unpaired photos and paintings.
* **SDEdit** on pretrained Stable Diffusion 1.5: noise the photo, then denoise it under a style prompt. Nothing is trained or fine-tuned.

Both are compared on the same 64 test photos for style quality, content preservation, image coherence and failure cases.

## Main finding

When both methods keep the same amount of the original scene, the CycleGAN is closer to real paintings on both VGG-based style metrics. At high strength SDEdit looks more like the painter to the eye (our reading, not tested), but it keeps much less of the scene and rewrites parts of it.

| Cost on one NVIDIA A16 GPU | CycleGAN | SDEdit |
|---|---|---|
| Training | 6.4 h (Van Gogh), 6.3 h (Ukiyo-e), 80,000 steps | none |
| Time per 256 x 256 image | 24 ms | 7.7 s |

![Trade-off between style and content](results/figures/tradeoff_style_vs_content.png)

## What is here

| Path | Content |
|---|---|
| `final_project.ipynb` | The whole project in one notebook, executed on the GPU server, with outputs |
| `notebook_src/`, `src/` | The notebook source parts and the modules the notebook writes |
| `scripts/` | Environment setup, downloads, training launcher, notebook and report builders |
| `report/` | The report (`report.pdf`) and its LaTeX source |
| `slides/` | The presentation, with speaker notes |
| `results/` | Metrics, figures, settings, versions and training loss logs |
| `results/outputs/` | The 2,048 generated images (CycleGAN snapshots and final; SDEdit strength, seed and guidance sweeps) |
| `results/runs/`, `logs/` | Per-image SDEdit timing records, and setup, training and run logs |
| `weights/` | The two final CycleGAN generators |
| `study/` | Plain-language walkthroughs and question-and-answer notes |
| `PROTOCOL.md` | The evaluation rules, written before any result existed |
| `GOAL.md`, `PLAN.md`, `DECISIONS.md`, `PROGRESS.md`, `QA_REPORT.md`, `ENV_REPORT.md`, `AGENTS.md`, `reviews/` | How the work was organised and checked |

Generated images are named after their input photo. The photo names contain `:`, which Windows does not allow, so the files here use `-` instead (`2014-08-01 22-38-22.png` is photo `2014-08-01 22:38:22`).

## Run it

Needs Linux, Python 3.12, an NVIDIA GPU with at least 8 GB free, and internet for the first run.

```bash
bash scripts/env_setup.sh            # virtual environment, PyTorch and requirements
bash scripts/download_assets.sh      # datasets, Stable Diffusion 1.5, CLIP, VGG-19 (about 4.5 GB)
source .venv/bin/activate
QUICK_RUN=1 jupyter nbconvert --to notebook --execute final_project.ipynb --output executed_quick.ipynb \
    --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3     # a few minutes, numbers meaningless
```

The full run takes about 7 to 8 hours, mostly GAN training. Drop `QUICK_RUN=1` and use `--output final_project_executed.ipynb`.

To skip training, copy `weights/cyclegan_<style>_G_p2a_final.pt` to `checkpoints/gan_<style>/G_p2a_final.pt` and create `checkpoints/gan_<style>/done.json` from `results/headline.json` (`gan_cost`).

Datasets (`vangogh2photo` and `ukiyoe2photo`, Zhu et al. 2017) and third-party model weights are downloaded by the script and are not stored in this repository.

## Written for this project, and reused

Written for this project: the CycleGAN generator and discriminator wiring, its three losses, image pool and training loop; the SDEdit noise schedule, noising step, DDIM step, guidance and loop; the metrics, the equal-content comparison and the bootstrap. Reused for plumbing: PyTorch layers and optimisers; the pretrained Stable Diffusion U-Net, VAE and text encoder (`diffusers`, `transformers`); VGG-19 and CLIP weights.

## AI assistance

The implementation was built with an AI coding assistant (Claude Code) under my direction. It wrote the code, ran the experiments on the university GPU server and drafted the documents. A separate read-only AI review pass checked the plan and the finished material (`reviews/`).

## Limits

One GAN training seed per style. The GAN learns from example paintings, while SDEdit takes the style from a text prompt and a pretrained model. The 256-pixel photos are enlarged to 512 for Stable Diffusion. Coherence metrics are proxies. GPU nondeterminism means a rerun can differ slightly.

## References

The papers are listed at the end of `report/report.pdf`.

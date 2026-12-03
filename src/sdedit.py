"""SDEdit on Stable Diffusion 1.5, written for this project (my code for the algorithm;
the pretrained U-Net, VAE and text encoder are library plumbing)."""
import argparse, json, os, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

SD_PATTERNS = ["model_index.json", "scheduler/*", "tokenizer/*", "unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors",
               "vae/config.json", "vae/diffusion_pytorch_model.fp16.safetensors", "text_encoder/config.json",
               "text_encoder/model.fp16.safetensors"]


def alphas_cumprod(beta_start=0.00085, beta_end=0.012, n=1000):
    """a_t = how much of the clean picture is left at noise level t (Stable Diffusion's 'scaled linear' schedule)."""
    betas = torch.linspace(beta_start ** 0.5, beta_end ** 0.5, n, dtype=torch.float64) ** 2   # noise added per step
    return torch.cumprod(1.0 - betas, dim=0).float()                                          # product of what is kept


def ddim_timesteps(n_steps, n_train=1000):
    """Evenly spaced noise levels from noisy to clean, e.g. 50 steps: 981, 961, ..., 21, 1."""
    stride = n_train // n_steps
    return [i * stride + 1 for i in reversed(range(n_steps))]


def add_noise(z0, eps, t, ab):
    """Forward process in one jump: z_t = sqrt(a_t) * z0 + sqrt(1 - a_t) * eps."""
    return ab[t].sqrt() * z0 + (1 - ab[t]).sqrt() * eps


def ddim_step(z_t, eps_hat, t, t_prev, ab):
    """One deterministic DDIM step from noise level t down to t_prev (t_prev < 0 means 'finish')."""
    a_t = ab[t]
    a_prev = ab[t_prev] if t_prev >= 0 else ab[0]
    z0_hat = (z_t - (1 - a_t).sqrt() * eps_hat) / a_t.sqrt()          # guess of the clean latent
    return a_prev.sqrt() * z0_hat + (1 - a_prev).sqrt() * eps_hat     # re-noise the guess to the lower level
def load_sd(repo, device="cuda"):
    from huggingface_hub import snapshot_download
    from diffusers import AutoencoderKL, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer
    path = snapshot_download(repo, allow_patterns=SD_PATTERNS)
    kw = dict(torch_dtype=torch.float16, variant="fp16")
    sd = SimpleNamespace(device=device)
    sd.vae = AutoencoderKL.from_pretrained(path, subfolder="vae", **kw).to(device).eval()
    sd.unet = UNet2DConditionModel.from_pretrained(path, subfolder="unet", **kw).to(device).eval()
    sd.text_encoder = CLIPTextModel.from_pretrained(path, subfolder="text_encoder", **kw).to(device).eval()
    sd.tokenizer = CLIPTokenizer.from_pretrained(path, subfolder="tokenizer")
    sd.ab = alphas_cumprod().to(device)
    sd.scale = sd.vae.config.scaling_factor          # 0.18215: puts latents at roughly unit scale
    sd._text_cache = {}
    return sd


@torch.no_grad()
def encode_text(sd, prompt):
    if prompt not in sd._text_cache:
        ids = sd.tokenizer([prompt], padding="max_length", max_length=sd.tokenizer.model_max_length,
                           truncation=True, return_tensors="pt").input_ids.to(sd.device)
        sd._text_cache[prompt] = sd.text_encoder(ids)[0]
    return sd._text_cache[prompt]
@torch.no_grad()
def sdedit(sd, photo01, prompt, negative, strength, seed, steps=50, guidance=7.5):
    """photo01: (3, 256, 256) tensor in [0, 1]. Returns the restyled image (3, 256, 256) in [0, 1]."""
    dev = sd.device
    x = F.interpolate(photo01[None].to(dev), size=(512, 512), mode="bicubic", align_corners=False).clamp(0, 1) * 2 - 1
    z0 = sd.vae.encode(x.half()).latent_dist.mode().float() * sd.scale            # (1, 4, 64, 64) latent of the photo
    timesteps = ddim_timesteps(steps)
    n_run = int(steps * strength)                                                   # how many denoising steps to run
    if n_run == 0:
        z = z0                                                                      # strength 0: nothing changes
    else:
        run = timesteps[steps - n_run:]                                             # the last n_run (least noisy) levels
        gen = torch.Generator(device=dev).manual_seed(seed)
        eps0 = torch.randn(z0.shape, generator=gen, device=dev)                     # the static, fixed by the seed
        z = add_noise(z0, eps0, run[0], sd.ab)                                      # cover the photo with part of the static
        text = torch.cat([encode_text(sd, negative), encode_text(sd, prompt)])      # [empty/negative hint, real hint]
        for i, t in enumerate(run):
            t_prev = run[i + 1] if i + 1 < len(run) else -1
            eps_pair = sd.unet(torch.cat([z, z]).half(), torch.tensor(t, device=dev), encoder_hidden_states=text).sample.float()
            eps_neg, eps_txt = eps_pair.chunk(2)
            eps = eps_neg + guidance * (eps_txt - eps_neg)                          # classifier-free guidance
            z = ddim_step(z, eps, t, t_prev, sd.ab)
    img = sd.vae.decode((z / sd.scale).half()).sample.float()
    img = ((img.clamp(-1, 1) + 1) / 2)
    return F.interpolate(img, size=(256, 256), mode="bicubic", antialias=True, align_corners=False).clamp(0, 1)[0].cpu()
NEGATIVE = "photograph, photo, realistic, blurry, low quality, text, watermark"
PROMPT_CANDIDATES = {
    "vangogh": ["a landscape painting in the style of Vincent van Gogh, thick swirling brushstrokes, post-impressionism, oil on canvas",
                "an oil painting of a landscape by Vincent van Gogh"],
    "ukiyoe": ["a ukiyo-e Japanese woodblock print of a landscape, flat colors, bold outlines, in the style of Hokusai and Hiroshige",
               "a Japanese ukiyo-e landscape woodblock print"],
}
NEUTRAL = {"prompt": "a landscape", "negative": ""}
def tag_of(strength, seed, guidance):
    return f"s{round(strength * 100):02d}_seed{seed}_g{guidance:g}"


def build_jobs(cfg):
    """List of (group, strength, seed, guidance, n_photos). Main sweep first, then seeds, then controls."""
    n_all, n_sub = cfg["n_test"], cfg["sd_seed_subset"]
    mid = 0.6 if 0.6 in cfg["strengths"] else cfg["strengths"][len(cfg["strengths"]) // 2]
    g0 = cfg["sd_guidance"]
    jobs = [(st, s, 0, g0, n_all) for st in cfg["styles"] for s in cfg["strengths"]]
    jobs += [("neutral", mid, 0, g0, n_all)]
    jobs += [(st, s, sd_, g0, n_sub) for sd_ in cfg["sd_seeds"][1:] for st in cfg["styles"] for s in cfg["strengths"]]
    jobs += [(st, mid, 0, g, n_sub) for st in cfg["styles"] for g in ([3.0, 12.0] if len(cfg["sd_seeds"]) > 1 else [3.0])]
    return jobs


def run_sweep(cfg, res_dir, out_dir, shard=0, nshards=1):
    from src.common import read_json
    from src.data import load_rgb, PHOTO_DIR, ROOT
    res_dir, out_dir = Path(res_dir), Path(out_dir)
    names = (res_dir / "test_photos.txt").read_text().splitlines()   # file names contain spaces
    chosen = read_json(res_dir / "prompts_chosen.json")
    prompts = {**chosen, "neutral": NEUTRAL}
    work = [(j, nm) for j in build_jobs(cfg) for nm in names[: j[4]]]
    work = work[shard::nshards]
    sd = load_sd(cfg["sd_repo"], "cuda")
    log = open(res_dir / "runs" / f"sdedit_shard{shard}.jsonl", "a")
    for (group, s, seed, g, _), nm in work:
        dst = out_dir / group / tag_of(s, seed, g) / (Path(nm).stem + ".png")
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        photo = load_rgb(ROOT / "data" / PHOTO_DIR / "testB" / nm)
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.time()
        out = sdedit(sd, photo, prompts[group]["prompt"], prompts[group]["negative"], s, seed, cfg["sd_steps"], g)
        torch.cuda.synchronize(); dt = time.time() - t0
        Image.fromarray((out.permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8)).save(dst)
        log.write(json.dumps(dict(group=group, strength=s, seed=seed, guidance=g, photo=nm, seconds=round(dt, 3),
                                  peak_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))) + "\n"); log.flush()
    (res_dir / "runs" / f"sdedit_shard{shard}.done").write_text("ok")
    print("sweep shard done", shard, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True); ap.add_argument("--res-dir", required=True); ap.add_argument("--out-dir", required=True)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    run_sweep(json.load(open(a.cfg)), a.res_dir, a.out_dir, a.shard, a.nshards)

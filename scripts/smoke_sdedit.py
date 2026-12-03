"""Developer smoke test for src/sdedit.py (run on an idle GPU): loads SD, checks formulas, times one run."""
import os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["HF_HOME"] = str(ROOT / "cache" / "hf")
import numpy as np, torch
from PIL import Image
import src.sdedit as sdm
from src.data import load_rgb, photo_paths

t0 = time.time()
SD = sdm.load_sd("stable-diffusion-v1-5/stable-diffusion-v1-5", "cuda")
print("loaded", round(time.time() - t0), "s; mem GB", round(torch.cuda.memory_allocated() / 1e9, 2), flush=True)
photo = load_rgb(photo_paths("test")[0])
for s in (0.0, 0.5, 0.8):
    torch.cuda.synchronize(); t0 = time.time()
    out = sdm.sdedit(SD, photo, sdm.PROMPT_CANDIDATES["vangogh"][0], sdm.NEGATIVE, s, 0, 50, 7.5)
    torch.cuda.synchronize()
    mse = float(((out - photo) ** 2).mean())
    print(f"strength {s}: {time.time()-t0:.1f}s  mse_vs_input {mse:.4f}  peak GB {torch.cuda.max_memory_allocated()/1e9:.2f}", flush=True)
    Image.fromarray((out.permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8)).save(ROOT / "logs" / f"smoke_sdedit_s{int(s*100)}.png")
Image.fromarray((photo.permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8)).save(ROOT / "logs" / "smoke_sdedit_input.png")
print("SMOKE_OK")

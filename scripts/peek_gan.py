"""Developer helper: render 4 validation photos through the newest GAN snapshots to eyeball training progress.
Usage: CUDA_VISIBLE_DEVICES=<idle gpu> python scripts/peek_gan.py [style]  -> logs/peek_<style>.png"""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np, torch
from PIL import Image
from src.cyclegan import load_generator, translate
from src.data import load_rgb, select_photo_splits, ROOT as R

style = sys.argv[1] if len(sys.argv) > 1 else "vangogh"
ck = ROOT / "checkpoints" / f"gan_{style}"
snaps = sorted(ck.glob("G_p2a_step*.pt"), key=lambda p: int(p.stem.split("step")[1]))
_, val = select_photo_splits(64, 8, 0)
imgs = torch.stack([load_rgb(ROOT / "data" / "vangogh2photo" / "testB" / n) for n in val[:4]])
rows = [torch.cat(list(imgs), 2)]
for s in snaps[-3:]:
    G = load_generator(s, 6, "cuda")
    rows.append(torch.cat(list(translate(G, imgs, "cuda")), 2))
    print("rendered", s.name)
grid = torch.cat(rows, 1)
Image.fromarray((grid.permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8)).save(ROOT / "logs" / f"peek_{style}.png")
print("saved")

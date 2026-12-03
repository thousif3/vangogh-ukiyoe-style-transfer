"""Dataset helpers (my code). Domain A = paintings of one style, domain B = landscape photographs."""
import random
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T
from src.common import ROOT, list_images

STYLE_DIR = {"vangogh": "vangogh2photo", "ukiyoe": "ukiyoe2photo"}
PHOTO_DIR = "vangogh2photo"      # both styles use the same photographs (decision D5 in DECISIONS.md)


def painting_paths(style, split):          # split: "train" or "test"
    return list_images(ROOT / "data" / STYLE_DIR[style] / f"{split}A")


def photo_paths(split):
    return list_images(ROOT / "data" / PHOTO_DIR / f"{split}B")


def select_photo_splits(n_test, n_val, seed=0):
    """Fixed random draw of test photos, then a disjoint validation set (used only to choose prompts)."""
    files = [p.name for p in photo_paths("test")]
    draw = random.Random(seed).sample(files, n_test + n_val)
    return draw[:n_test], draw[n_test:]


def load_rgb(path, size=256):
    """Read an image file as a float tensor (3, size, size) with values in [0, 1]."""
    img = Image.open(path).convert("RGB")
    if img.size != (size, size):
        img = img.resize((size, size), Image.BICUBIC)
    return torch.from_numpy(np.asarray(img).astype(np.float32) / 255.0).permute(2, 0, 1)


class ImageFolderDataset(Dataset):
    """Training data: resize to 286, random crop to 256, random flip, then scale to [-1, 1]."""
    def __init__(self, paths, size=256):
        self.paths = list(paths)
        self.tf = T.Compose([T.Resize(size + 30, T.InterpolationMode.BICUBIC), T.RandomCrop(size),
                             T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize((0.5,) * 3, (0.5,) * 3)])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB"))

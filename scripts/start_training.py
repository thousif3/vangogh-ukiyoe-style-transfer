"""Optional shortcut: start both CycleGAN trainings from a terminal (the notebook, section 4, does the same).
Usage:  python scripts/start_training.py          (full run)       QUICK_RUN=1 python scripts/start_training.py
Each job runs detached on its own idle GPU, writes logs/gan_<style>_<tag>.log, and resumes from checkpoints."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["HF_HOME"] = str(ROOT / "cache" / "hf")
os.environ["TORCH_HOME"] = str(ROOT / "cache" / "torch")
from src.common import make_cfg, write_json, pick_idle_gpus, launch_detached

quick = os.environ.get("QUICK_RUN", "0") == "1"
tag = "quick" if quick else "full"
res = ROOT / ("results_quick" if quick else "results")
ckpt = ROOT / ("checkpoints_quick" if quick else "checkpoints")
cfg = make_cfg(quick)
write_json(res / "config.json", cfg)
gpus = pick_idle_gpus(len(cfg["styles"]))
print("idle GPUs:", gpus)
for style, gpu in zip(cfg["styles"], gpus):
    ck = ckpt / f"gan_{style}"
    cmd = [sys.executable, "-m", "src.cyclegan", "--style", style, "--cfg", str(res / "config.json"),
           "--ckpt-dir", str(ck), "--out-dir", str(res / f"gan_{style}")]
    print(style, launch_detached(cmd, gpu, ROOT / "logs" / f"gan_{style}_{tag}.log", ck / "pid", ck / "done.json"))

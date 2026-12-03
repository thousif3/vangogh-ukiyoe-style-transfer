"""Small helpers shared by the notebook and the background scripts (my code)."""
import os, json, random, subprocess
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
IMG_EXT = {".jpg", ".jpeg", ".png"}


def set_seed(seed):
    """Fix all random number generators so that a run can be repeated."""
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def gpu_table():
    """Ask nvidia-smi for memory in use and utilisation of every GPU that answers."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    rows = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 4 and all(p.replace(".", "").isdigit() for p in parts):
            rows.append(dict(index=int(parts[0]), used_mb=int(parts[1]), total_mb=int(parts[2]), util=int(parts[3])))
    return rows


def pick_idle_gpus(n, max_used_mb=1000, max_util=10, exclude=()):
    """Return up to n GPU indices that look idle (little memory used, low utilisation)."""
    idle = [r["index"] for r in gpu_table()
            if r["used_mb"] <= max_used_mb and r["util"] <= max_util and r["index"] not in exclude]
    return idle[:n]


def list_images(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXT)


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def read_json(path):
    with open(path) as f:
        return json.load(f)


def make_cfg(quick):
    """Every setting of the project in one dictionary (quick=True shrinks all jobs to a few minutes)."""
    return dict(
        seed=0,
        image_size=256,
        n_test=4 if quick else 64,           # test photos (the same for both styles and both methods)
        n_val=2 if quick else 8,             # validation photos, only for choosing prompts
        styles=["vangogh", "ukiyoe"],
        # CycleGAN (section 4)
        gan_steps=60 if quick else 80000,
        gan_snapshots=[20, 40, 60] if quick else [5000, 10000, 20000, 40000, 60000],
        gan_save_every=20 if quick else 1000,
        gan_lr=2e-4, gan_lambda_cycle=10.0, gan_lambda_identity=5.0, gan_blocks=6, gan_pool=50,
        # SDEdit (section 5)
        sd_repo="stable-diffusion-v1-5/stable-diffusion-v1-5",
        sd_steps=10 if quick else 50,
        sd_guidance=7.5,
        strengths=[0.5, 0.8] if quick else [0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
        sd_seeds=[0] if quick else [0, 1, 2],
        sd_seed_subset=2 if quick else 16,    # seeds 1 and 2 are run on the first 16 test photos only
    )


def pid_alive(pid):
    """True if the process exists and is not a finished-but-unreaped child ("zombie")."""
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return True


def launch_detached(cmd, gpu, log_path, pid_path, done_path=None):
    """Start `cmd` as a background process on GPU `gpu` that survives a closed notebook or terminal.
    Skips the launch if the job already finished (done_path exists) or is still running (pid file)."""
    import sys
    if done_path is not None and Path(done_path).exists():
        return None, "finished earlier"
    pid_path = Path(pid_path)
    if pid_path.exists() and pid_alive(int(pid_path.read_text())):
        return int(pid_path.read_text()), "already running"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER="PCI_BUS_ID", PYTHONUNBUFFERED="1")
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=open(log_path, "a"), stderr=subprocess.STDOUT, start_new_session=True)
    pid_path.parent.mkdir(parents=True, exist_ok=True)
    pid_path.write_text(str(p.pid))
    return p.pid, f"started on GPU {gpu}"

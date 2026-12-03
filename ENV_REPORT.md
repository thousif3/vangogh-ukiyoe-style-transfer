# ENV_REPORT.md: environment record

Recorded on Nov 22, 2026 on the university GPU server. Full package list: `results/env_freeze.txt`. GPU proof: `logs/gpu_proof.txt` and `results/gpu_proof.txt`.

| Item | Value |
|---|---|
| Host | `ml.luddy.indianapolis.iu.edu` (university JupyterHub server, shared) |
| OS / kernel | Ubuntu 24.04.5 LTS, Linux 6.8.0-149 |
| CPU / RAM | 64 logical CPUs, about 995 GB RAM (shared) |
| GPUs | 32 NVIDIA A16 listed, 15,356 MiB each; GPUs 0 to 23 answer `nvidia-smi`, 24 to 31 report "Unable to determine the device handle" and are not used. Driver 580.178.04, CUDA 13.0 runtime on the host; PyTorch uses CUDA 12.8 wheels |
| Python | 3.12.3, virtual environment `.venv` inside the project folder |
| PyTorch / torchvision | 2.11.0+cu128 / 0.26.0+cu128 |
| diffusers / transformers | 0.43.0 / 5.24.0 |
| numpy / pandas / matplotlib / scipy / pillow | 2.5.4 / 3.1.1 / 3.11.2 / 1.18.1 / 13.0.0 |
| Disk | shared home volume, 8.2 TB, 810 GB free at the time; project size in `MANIFEST.md` |
| Internet | reachable: pypi.org, download.pytorch.org, huggingface.co, github.com, efrosgans.eecs.berkeley.edu |
| TeX | not installed on the server; the report is compiled on the student's laptop (MiKTeX 25.12) |

Notes: the project sets `HF_HOME` and `TORCH_HOME` to folders inside `final_project/cache/` and `PIP_CACHE_DIR` to `final_project/cache/pip`, so nothing is written outside the project folder. The GPUs are shared: other users' jobs ran at 100 percent utilisation on other GPUs during the work; each job here used one GPU that showed under 1 GB used and under 10 percent utilisation when it started.

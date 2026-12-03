#!/usr/bin/env bash
# Downloads the two style datasets and the Stable Diffusion 1.5 weights (fp16) into the project folder.
# Safe to re-run: finished downloads are skipped.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
source .venv/bin/activate
export HF_HOME="$ROOT/cache/hf" TORCH_HOME="$ROOT/cache/torch"
mkdir -p data

# CycleGAN datasets (Zhu et al. 2017): A = paintings, B = photographs
BASE=https://efrosgans.eecs.berkeley.edu/cyclegan/datasets
for NAME in vangogh2photo ukiyoe2photo; do
  if [ ! -d "data/$NAME/trainA" ]; then
    curl -sSL -o "data/$NAME.zip" "$BASE/$NAME.zip"
    unzip -q -o "data/$NAME.zip" -d data
    rm -f "data/$NAME.zip"
  fi
  echo "$NAME: trainA=$(ls data/$NAME/trainA | wc -l) trainB=$(ls data/$NAME/trainB | wc -l) testA=$(ls data/$NAME/testA | wc -l) testB=$(ls data/$NAME/testB | wc -l)"
done

# Stable Diffusion 1.5 (fp16 safetensors only, about 2.5 GB) and CLIP ViT-B/32 for evaluation
python - <<'EOF'
from huggingface_hub import snapshot_download
p = snapshot_download("stable-diffusion-v1-5/stable-diffusion-v1-5",
    allow_patterns=["model_index.json","scheduler/*","tokenizer/*","unet/config.json","unet/diffusion_pytorch_model.fp16.safetensors",
                    "vae/config.json","vae/diffusion_pytorch_model.fp16.safetensors","text_encoder/config.json","text_encoder/model.fp16.safetensors"])
print("SD15", p)
p = snapshot_download("openai/clip-vit-base-patch32", allow_patterns=["*.json","*.txt","pytorch_model.bin"])
print("CLIP", p)
import torchvision
torchvision.models.vgg19(weights=torchvision.models.VGG19_Weights.IMAGENET1K_V1)
print("VGG19 ok")
EOF
du -sh data cache
echo "DOWNLOAD_OK"

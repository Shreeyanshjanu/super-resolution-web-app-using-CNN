#!/usr/bin/env bash
# One-shot Kaggle pipeline: setup -> clean SEN2NAIP -> cache latents -> fine-tune -> evaluate.
# Run from the repo root in a Kaggle notebook with GPU T4 x2 and internet enabled:
#   !git clone -b finetune-sen2naip https://github.com/Shreeyanshjanu/super-resolution-web-app-using-CNN srm
#   !cd srm && bash training/kaggle_pipeline.sh
# Results land in /kaggle/working (finetune/ldsrs2_finetuned.ckpt, eval/summary.json, eval/compare_*.png).
set -euo pipefail

WORK=${WORK:-/kaggle/working}
TMP=${TMP:-/kaggle/temp}
STEPS=${STEPS:-4000}
mkdir -p "$WORK" "$TMP"

echo "== setup =="
TORCH=$(python -c "import torch; print(torch.__version__)")
pip install -q opensr-model opensr-utils omegaconf pytorch-lightning rasterio affine \
    scikit-image lpips requests filelock pydantic pyproj "torch==${TORCH}"
python -m scripts.download_model
nvidia-smi -L || true

echo "== dataset =="
if [ ! -f "$TMP/sen2naip/summary.json" ]; then
    python -m training.prepare_dataset --raw "$TMP/raw" --out "$TMP/sen2naip"
fi
cat "$TMP/sen2naip/summary.json"

echo "== latents =="
GPUS=$(python -c "import torch; print(max(torch.cuda.device_count(), 1))")
pids=()
for g in $(seq 0 $((GPUS - 1))); do
    CUDA_VISIBLE_DEVICES=$g python -m training.encode_latents --data "$TMP/sen2naip" --out "$TMP/latents" \
        --shard "$g" --shards "$GPUS" > "$WORK/encode$g.log" 2>&1 &
    pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
tail -n 2 "$WORK"/encode*.log

echo "== fine-tune =="
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m training.finetune \
    --latents "$TMP/latents" --out "$WORK/finetune" --steps "$STEPS" --batch 4 --accum 2 --crop 112 \
    2>&1 | tee "$WORK/train.log" | grep -E "val|saved|step [0-9]*000/"

echo "== evaluate =="
if [ -f "$WORK/finetune/ldsrs2_finetuned.ckpt" ]; then
    CUDA_VISIBLE_DEVICES=0 python -m training.evaluate --data "$TMP/sen2naip" \
        --finetuned "$WORK/finetune/ldsrs2_finetuned.ckpt" --out "$WORK/eval" \
        --steps 50 --limit 120 --batch 8 2>&1 | tee "$WORK/eval.log"
    cat "$WORK/eval/summary.json"
else
    echo "Fine-tuning never beat the pretrained model; no checkpoint saved."
fi
rm -f opensr-ldsrs2_v1_0_0.ckpt   # keep only the useful outputs in /kaggle/working
echo "== done =="

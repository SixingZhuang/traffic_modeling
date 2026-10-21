#!/bin/bash
#SBATCH --job-name=dino_nyc
#SBATCH --partition=general-gpu
#SBATCH --account=engr-lab-jacobsn
#SBATCH --gpus=a6000:1
#SBATCH --cpus-per-task=13
#SBATCH --mem=96G
#SBATCH --time=3-00:00:00
#SBATCH --output=%x_%j.out

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TMPDIR="$HOME/storage/tmp"
mkdir -p "$TMPDIR"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dinov3
cd "$HOME/storage/traffic_modeling/baselines/image-driven"

# DINOv3-SAT backbone (frozen); NO --pretrain (that is the CAFormer init).
# batch 2 x accumulate 8 = effective 16, matching the CAFormer baseline.
python main.py \
  --backbone=dinov3 \
  --batch_size=2 \
  --save_dir="$HOME/storage/traffic_modeling/logs_dino_nyc/"

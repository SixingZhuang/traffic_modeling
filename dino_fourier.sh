#!/bin/bash
#SBATCH --job-name=dino_fourier
#SBATCH --partition=general-gpu
#SBATCH --account=engr-lab-jacobsn
#SBATCH --gpus=a100-sxm4:1
#SBATCH --cpus-per-task=13
#SBATCH --mem=192G
#SBATCH --time=15:00:00
#SBATCH --output=%x_%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s.zhuang@wustl.edu

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TMPDIR="$HOME/storage/tmp"
mkdir -p "$TMPDIR"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dinov3
cd "$HOME/storage/traffic_modeling/baselines/image-driven"

# Extension B (plan §5B/§6): direction-resolved Student's-t speed head, speed as a
# Fourier series in heading (order 2: a0, a1, b1, a2, b2; isotropic variance).
# Everything else identical to dino_nospm.sh (the scalar baseline), so the
# comparison isolates the directional terms. Same seed (main.py default 2).
python main.py \
  --backbone=dinov3_nospm \
  --decoder=cnn \
  --speed_head=fourier \
  --fourier_order=2 \
  --scale_order=0 \
  --batch_size=16 \
  --learning_rate=4e-4 \
  --max_epochs=20 \
  --patience=8 \
  --save_dir="$HOME/storage/traffic_modeling/logs_dino_nospm_fourier/"

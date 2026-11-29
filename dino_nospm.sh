#!/bin/bash
#SBATCH --job-name=dino_nospm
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

# Ablation of the SPM run (logs_dino_adapt_cnn): identical settings, but the encoder
# is DinoEncoderNoSPM -> only [c3 64^2, c4 32^2]; the cnn decoder upsamples on its
# own (skip at 64^2 only). Trained from scratch, same seed (main.py default 2).
python main.py \
  --backbone=dinov3_nospm \
  --decoder=cnn \
  --batch_size=16 \
  --learning_rate=4e-4 \
  --max_epochs=20 \
  --patience=8 \
  --save_dir="$HOME/storage/traffic_modeling/logs_dino_nospm_cnn/"

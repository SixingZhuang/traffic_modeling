#!/bin/bash
#SBATCH --job-name=holdout_hours
#SBATCH --partition=general-gpu
#SBATCH --account=engr-lab-jacobsn
#SBATCH --gpus=a100-sxm4:1
#SBATCH --cpus-per-task=13
#SBATCH --mem=96G
#SBATCH --time=3-00:00:00
#SBATCH --output=%x_%j.out

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# redirect worker temp files off the small node /tmp (it filled up and stalled workers)
export TMPDIR="$HOME/storage/tmp"
mkdir -p "$TMPDIR"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate image-driven
cd "$HOME/storage/traffic_modeling/baselines/image-driven"

python main.py \
  --batch_size=4 \
  --holdout="3,9,15,21" \
  --holdout_field=hour \
  --pretrain="$HOME/storage/traffic_modeling/data/pretrain.ckpt" \
  --save_dir="$HOME/storage/traffic_modeling/logs_holdout_hours/" \
  --resume="$HOME/storage/traffic_modeling/logs_holdout_hours/geo_mlp_student_multitask/lightning_logs/version_0/checkpoints/last.ckpt"

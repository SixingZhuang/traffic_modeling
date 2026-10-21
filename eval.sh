#!/bin/bash
#SBATCH --job-name=eval-repro
#SBATCH --partition=general-gpu
#SBATCH --account=engr-lab-jacobsn
#SBATCH --gpus=a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=eval-repro-%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s.zhuang@wustl.edu

source "$HOME/conda/etc/profile.d/conda.sh"
conda activate image-driven

nvidia-smi
python -c "import torch; print('cuda:', torch.cuda.is_available())"

mkdir -p ~/storage/traffic_modeling/audit
cd ~/storage/traffic_modeling/baselines/image-driven/eval
python compute_speed_metrics.py 2>&1 | tee ~/storage/traffic_modeling/audit/repro_eval_new_york.log

echo "=== EXIT CODE: ${PIPESTATUS[0]} ==="

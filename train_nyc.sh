#!/bin/bash
#SBATCH --job-name=train-nyc
#SBATCH --partition=general-gpu
#SBATCH --account=engr-lab-jacobsn
#SBATCH --gpus=a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=4-00:00:00
#SBATCH --output=train-nyc-%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s.zhuang@wustl.edu

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
source "$HOME/conda/etc/profile.d/conda.sh"
conda activate image-driven
cd ~/storage/traffic_modeling/baselines/image-driven
python main.py \
  --pretrain="$HOME/storage/traffic_modeling/data/pretrain.ckpt" \
  --save_dir="$HOME/storage/traffic_modeling/logs_train/"

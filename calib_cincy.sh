#!/bin/bash
#SBATCH --job-name=calib-cincy
#SBATCH --partition=general-gpu
#SBATCH --account=engr-lab-jacobsn
#SBATCH --gpus=a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=calib-cincy-%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s.zhuang@wustl.edu

source "$HOME/conda/etc/profile.d/conda.sh"
conda activate image-driven
cd ~/storage/traffic_modeling
python src/eval/compute_calibration.py --split val  --city cincinnati
python src/eval/compute_calibration.py --split test --city cincinnati

#!/bin/bash
#SBATCH --job-name=dl-data
#SBATCH --partition=general-gpu
#SBATCH --account=engr-lab-jacobsn
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=8:00:00
#SBATCH --output=dl-data-%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s.zhuang@wustl.edu

source "$HOME/conda/etc/profile.d/conda.sh"
conda activate image-driven
mkdir -p ~/storage/traffic_modeling/data
cd ~/storage/traffic_modeling/data

echo "=== model.zip (model weights) ==="
gdown 1-SheCk6_ndW_I2NBN0v-06HgIFESEPN3 -O model.zip

echo "=== DTS++ sparse (reproduction) ==="
gdown 1s99G8MQyN6jg6tRYX8v3sezLeZmNTXtn -O dts++.zip

echo "=== DTS++ dense (future work) ==="
gdown 1MeGitCbeMYqFlkQG9mEL7gJ88ICM3sf2 -O dts++_dense.zip

echo "=== done ==="
ls -lh ~/storage/traffic_modeling/data

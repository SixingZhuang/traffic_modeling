#!/bin/bash
#SBATCH --job-name=unzip-data
#SBATCH --partition=general-gpu
#SBATCH --account=engr-lab-jacobsn
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=2:00:00
#SBATCH --output=unzip-data-%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s.zhuang@wustl.edu

cd ~/storage/traffic_modeling/data

echo "=== unzip dts++.zip ==="
unzip -q -o dts++.zip

echo "=== unzip model.zip ==="
unzip -q -o model.zip

echo "=== top-level after unzip ==="
ls -la ~/storage/traffic_modeling/data
echo "=== directories (depth 2) ==="
find ~/storage/traffic_modeling/data -maxdepth 2 -type d
echo "=== checkpoints found ==="
find ~/storage/traffic_modeling/data -iname "*.ckpt"
echo "=== split index files found ==="
find ~/storage/traffic_modeling/data -maxdepth 3 -iname "*_new_york.txt"
echo "=== done ==="

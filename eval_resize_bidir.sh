#!/bin/bash
#SBATCH --job-name=eval_resize_bidir
#SBATCH --partition=general-gpu
#SBATCH --account=engr-lab-jacobsn
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=3:00:00
#SBATCH --output=%x_%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s.zhuang@wustl.edu

# NYC test eval of: deconv (baseline) vs resize-conv vs resize-conv + bidir head.
source "$HOME/conda/etc/profile.d/conda.sh"
conda activate image-driven

R=~/storage/traffic_modeling
declare -A RUNS=(
  [deconv]=$R/logs_dino_nospm_cnn/
  [resize]=$R/logs_dino_nospm_resize/
  [resize_bidir]=$R/logs_dino_nospm_resize_bidir/
)

echo "=== [1] val curves (best epoch / RMSE) ==="
cd $R
python src/eval/run_roster.py \
  "deconv=${RUNS[deconv]}=cnn" \
  "resize=${RUNS[resize]}=cnn" \
  "resize_bidir=${RUNS[resize_bidir]}=cnn"

for tag in deconv resize resize_bidir; do
  echo "=== [2] $tag: test speed RMSE / MAE / R2 ==="
  cd $R/baselines/image-driven/eval
  python compute_speed_metrics.py --decoder=cnn --save_dir=${RUNS[$tag]}

  echo "=== [3] $tag: test calibration ==="
  cd $R
  python src/eval/compute_calibration.py --decoder=cnn --save_dir=${RUNS[$tag]} \
    --out_dir=$R/audit/calibration/$tag
done

echo "=== [4] resize: decoder stages (checkerboard should be gone) ==="
cd $R
python src/eval/visualize_decoder_stages.py --save_dir=${RUNS[resize]} --tag=resize

echo "=== [4b] side-by-side outputs: deconv vs resize vs resize_bidir ==="
python src/eval/compare_upsampling.py \
  --runs "deconv=${RUNS[deconv]},resize=${RUNS[resize]},resize_bidir=${RUNS[resize_bidir]}" \
  --n_draw 10 --seed 0 --n_stats 100

echo "=== [5] resize_bidir: bidirectional head ==="
python src/eval/bidir_eval.py --save_dir=${RUNS[resize_bidir]} --tag=resize_bidir

echo "=== DONE ==="

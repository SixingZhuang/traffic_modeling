#!/bin/bash
#SBATCH --job-name=dino_nospm_resize_bidir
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

# Same as dino_nospm_resize.sh (logs_dino_nospm_resize) + a two-way-road head
# (--bidir=True: 2nd channel on the road decoder, BCE on GT road pixels, labels =
# (u->v) and (v->u) both in the tile geojson). Base run comment:
# Same as dino_nospm.sh (logs_dino_nospm_cnn) except the cnn decoder's 5 x2
# upsamplings: ConvTranspose2d(k3,s2) -> bilinear x2 + Conv2d(k3,p1) (resize-conv),
# to remove the decoder-made 32 px checkerboard. Same seed (main.py default 2).
python main.py \
  --backbone=dinov3_nospm \
  --decoder=cnn \
  --upsample=resize \
  --bidir=True \
  --batch_size=16 \
  --learning_rate=4e-4 \
  --max_epochs=20 \
  --patience=8 \
  --save_dir="$HOME/storage/traffic_modeling/logs_dino_nospm_resize_bidir/"

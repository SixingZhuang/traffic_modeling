# Copyright © 2026.
"""Side-by-side model outputs: does resize-conv remove the 32-px checkerboard?

Same test tiles, same colour scale, one row per model (e.g. deconv / resize /
resize_bidir). Per tile figure, columns:
  overhead | speed mu (all pixels) | speed mu (GT road only) | zoom of mu (nearest) |
  P(road) | 32-px fingerprint | spectrum of mu

32-px fingerprint: high-pass mu (mu - 32x32 box blur), cut the tile into 32x32
blocks and average all blocks -> a 32x32 "phase pattern". Image content averages
out across blocks; a decoder-made grid with period 32 (or 16, 8, ...) survives.
grid_amp = std of that pattern (km/h). deconv should show a structured pattern,
resize should be ~noise.

The summary (summary.png / summary.csv) averages the fingerprint over --n_stats
tiles, which is the cleaner number.

Usage (from repo root, GPU node):
  python src/eval/compare_upsampling.py \
    --runs "deconv=~/storage/traffic_modeling/logs_dino_nospm_cnn/,resize=~/storage/traffic_modeling/logs_dino_nospm_resize/" \
    --n_draw 10 --seed 0 --n_stats 100
Outputs: audit/upsampling_compare/idx<k>.png, summary.png, summary.csv
"""

import os
import sys
import glob
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter

REPO_ROOT = Path(__file__).resolve().parents[2]
IMAGE_DRIVEN = REPO_ROOT / "baselines" / "image-driven"
sys.path.insert(0, str(IMAGE_DRIVEN))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lmm import LMM  # noqa: E402
from data import DTSDataset  # noqa: E402
from nets.directional import speed_mean_var  # noqa: E402
from visualize_decoder_stages import spectrum  # noqa: E402

P = 32  # period under test (2^5 from five stride-2 upsamplings)


def load(save_dir, args, device):
  job = f"{os.path.expanduser(save_dir)}geo_{args.decoder}_{args.loss}_{args.method}"
  ckpt = sorted(glob.glob(f"{job}/lightning_logs/version_*/checkpoints/epoch*.ckpt"))[-1]
  print(f"[*] checkpoint: {ckpt}")
  model = LMM.load_from_checkpoint(ckpt, method=args.method, loss=args.loss,
                                   decoder=args.decoder, save_dir=save_dir)
  return model.to(device).eval()


@torch.no_grad()
def predict(model, inputs, device):
  out = model([x.unsqueeze(0).to(device) for x in inputs])
  road, speed = out[0], out[2]                      # bidir models add a 4th output
  mu, _ = speed_mean_var(model.net, speed)          # scalar head
  return mu[0, 0].cpu().numpy(), torch.sigmoid(road[0, 0]).cpu().numpy()


def phase_sums(mu, mask=None):
  """High-passed mu folded onto a PxP phase grid. Returns (sum, count) so it can be
  accumulated across tiles."""
  H, W = (mu.shape[0] // P) * P, (mu.shape[1] // P) * P
  hp = (mu - uniform_filter(mu, size=P, mode="reflect"))[:H, :W]
  m = np.ones_like(hp) if mask is None else mask[:H, :W].astype(float)
  s = (hp * m).reshape(H // P, P, W // P, P).sum((0, 2))
  c = m.reshape(H // P, P, W // P, P).sum((0, 2))
  return s, c


def fingerprint(s, c):
  pat = s / np.maximum(c, 1)
  return pat - pat.mean()


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--runs", required=True, type=str, help="label=save_dir,label=save_dir,...")
  ap.add_argument("--idx", default=None, type=str, help="tiles to draw (overrides --n_draw)")
  ap.add_argument("--n_draw", default=10, type=int, help="number of random tiles to draw")
  ap.add_argument("--seed", default=0, type=int)
  ap.add_argument("--n_stats", default=100, type=int, help="tiles for the summary metric")
  ap.add_argument("--split", default="test", type=str)
  ap.add_argument("--city", default="new_york", type=str)
  ap.add_argument("--method", default="multitask", type=str)
  ap.add_argument("--loss", default="student", type=str)
  ap.add_argument("--decoder", default="cnn", type=str)
  ap.add_argument("--zoom", default=64, type=int, help="half-size of the zoom crop (px)")
  ap.add_argument("--out_dir", default=f"{REPO_ROOT}/audit/upsampling_compare", type=str)
  args = ap.parse_args()

  runs = [r.split("=", 1) for r in args.runs.split(",")]
  labels = [r[0] for r in runs]
  device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
  os.makedirs(args.out_dir, exist_ok=True)

  ds = DTSDataset(args.split, city=args.city)
  if args.idx:
    draw = [int(i) for i in args.idx.split(",")]
  else:  # random, fixed seed -> same tiles every run / for every model
    draw = sorted(np.random.default_rng(args.seed).choice(
        len(ds), size=min(args.n_draw, len(ds)), replace=False).tolist())
  print(f"[*] drawing tiles: {draw}")
  stat_idx = np.unique(np.linspace(0, len(ds) - 1, args.n_stats).astype(int))
  todo = sorted(set(stat_idx) | set(draw))

  # ---- inference: one model at a time, keep only what we need
  maps = {lab: {} for lab in labels}                  # drawn tiles: (mu, proad)
  acc = {lab: {k: [0, 0] for k in ("all", "road")} for lab in labels}
  rows = []
  for lab, sd in runs:
    model = load(sd, args, device)
    for n, i in enumerate(todo):
      inputs, targets = ds[i]
      mu, proad = predict(model, inputs, device)
      gt = targets[0].numpy() > 0
      if i in draw:
        maps[lab][i] = (mu, proad)
      if i in stat_idx:
        for k, m in (("all", None), ("road", gt)):
          s, c = phase_sums(mu, m)
          acc[lab][k][0] = acc[lab][k][0] + s
          acc[lab][k][1] = acc[lab][k][1] + c
        rows.append(dict(model=lab, idx=i,
                         grid_amp_all=fingerprint(*phase_sums(mu)).std(),
                         grid_amp_road=fingerprint(*phase_sums(mu, gt)).std()
                         if gt.sum() > 0 else np.nan))
      print(f"  {lab} [{n + 1}/{len(todo)}]", end="\r")
    print()
    del model
    torch.cuda.empty_cache()

  # ---- per-tile figures
  for i in draw:
    inputs, targets = ds[i]
    overhead = np.transpose(inputs[0].numpy(), (1, 2, 0)).clip(0, 1)
    gt = targets[0].numpy() > 0
    allmu = np.concatenate([maps[l][i][0][gt] for l in labels]) if gt.sum() else \
        np.concatenate([maps[l][i][0].ravel() for l in labels])
    vmin, vmax = np.percentile(allmu, [2, 98])
    fps = {l: fingerprint(*phase_sums(maps[l][i][0])) for l in labels}
    fmax = max(np.abs(f).max() for f in fps.values()) or 1.0
    # zoom box: centre on the GT-road pixel nearest the tile centre
    H, W = gt.shape
    if gt.sum():
      yy, xx = np.nonzero(gt)
      k = np.argmin((yy - H / 2) ** 2 + (xx - W / 2) ** 2)
      cy, cx = int(yy[k]), int(xx[k])
    else:
      cy, cx = H // 2, W // 2
    h = args.zoom
    cy, cx = int(np.clip(cy, h, H - h)), int(np.clip(cx, h, W - h))

    nc = 7
    fig, ax = plt.subplots(len(labels), nc, figsize=(2.9 * nc, 3.1 * len(labels)),
                           squeeze=False)
    for r, l in enumerate(labels):
      mu, proad = maps[l][i]
      a = ax[r]
      a[0].imshow(overhead)
      a[0].add_patch(plt.Rectangle((cx - h, cy - h), 2 * h, 2 * h, fill=False, ec="r", lw=1))
      a[0].set_ylabel(l, fontsize=12)
      im = a[1].imshow(mu, cmap="viridis", vmin=vmin, vmax=vmax)
      a[2].imshow(np.where(gt, mu, np.nan), cmap="viridis", vmin=vmin, vmax=vmax)
      a[3].imshow(mu[cy - h:cy + h, cx - h:cx + h], cmap="viridis", vmin=vmin, vmax=vmax,
                  interpolation="nearest")
      a[4].imshow(proad, cmap="gray", vmin=0, vmax=1)
      a[5].imshow(fps[l], cmap="RdBu_r", vmin=-fmax, vmax=fmax, interpolation="nearest")
      per, p = spectrum(mu[None])
      a[6].loglog(per, p, lw=0.8)
      for q in (2, 4, 8, 16, 32):
        a[6].axvline(q, ls="--", lw=0.5, c="gray")
      a[6].set_xlim(512, 1.8)
      a[6].set_xticks([32, 16, 8, 4, 2])
      a[6].set_xticklabels(["32", "16", "8", "4", "2"], fontsize=6)
      a[6].tick_params(which="both", labelsize=5)
      titles = ["overhead", "speed μ (all pixels)", "speed μ (GT road)",
                f"zoom μ ({2 * h}px)", "P(road)",
                f"32px fingerprint\namp={fps[l].std():.3f} km/h", "spectrum of μ"]
      for j in range(nc):
        if r == 0 or j == 5:
          a[j].set_title(titles[j], fontsize=8)
        if j < 6:
          a[j].set_xticks([])
          a[j].set_yticks([])
      fig.colorbar(im, ax=a[1], fraction=0.046)
    fig.suptitle(f"{args.split} idx {i}  (same colour scale across rows)", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{args.out_dir}/idx{i}.png", dpi=120)
    plt.close(fig)
    print(f"[*] saved {args.out_dir}/idx{i}.png")

  # ---- summary over n_stats tiles
  df = pd.DataFrame(rows)
  df.to_csv(f"{args.out_dir}/per_tile.csv", index=False)
  summ = []
  fig, ax = plt.subplots(2, len(labels), figsize=(3.2 * len(labels), 6.4), squeeze=False)
  fpa = {l: {k: fingerprint(*acc[l][k]) for k in ("all", "road")} for l in labels}
  for r, k in enumerate(("all", "road")):
    fmax = max(np.abs(fpa[l][k]).max() for l in labels) or 1.0
    for j, l in enumerate(labels):
      amp = fpa[l][k].std()
      summ.append(dict(model=l, pixels=k, pooled_grid_amp=amp,
                       mean_tile_grid_amp=df[df.model == l][f"grid_amp_{k}"].mean()))
      ax[r, j].imshow(fpa[l][k], cmap="RdBu_r", vmin=-fmax, vmax=fmax,
                      interpolation="nearest")
      ax[r, j].set_title(f"{l} ({k} px)\namp={amp:.3f} km/h", fontsize=9)
      ax[r, j].axis("off")
  fig.suptitle(f"32-px fingerprint pooled over {len(stat_idx)} {args.split} tiles", fontsize=10)
  fig.tight_layout()
  fig.savefig(f"{args.out_dir}/summary.png", dpi=130)
  plt.close(fig)
  summ = pd.DataFrame(summ)
  summ.to_csv(f"{args.out_dir}/summary.csv", index=False)
  print("\n" + summ.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
  main()

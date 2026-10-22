# Copyright © 2026.
"""Visualize the model's output for one DTS tile in four panels:
overhead | orientation (hue, full brightness) | speed (mu) | combined field
(hue = orientation, brightness = speed). --mode axis uses a doubled-angle
expectation (robust to the theta/theta+180 bimodality); --mode heading uses the
argmax bin (directed). Angle convention: theta=0 East, +pi/2 North, CCW (CVPR 2020).
Usage: python src/eval/visualize_field.py --idx 0 --mode axis
"""

import os
import sys
import glob
import argparse
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb

REPO_ROOT = Path(__file__).resolve().parents[2]
IMAGE_DRIVEN = REPO_ROOT / "baselines" / "image-driven"
sys.path.insert(0, str(IMAGE_DRIVEN))

import utils  # noqa: E402
from lmm import LMM  # noqa: E402
from data import DTSDataset  # noqa: E402

# The 16 bins uniformly divide [-pi, pi] (CVPR 2020): bin b center below.
BIN_CENTERS = -np.pi + (2 * np.arange(16) + 1) * (np.pi / 16)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--idx", default=0, type=int)
  ap.add_argument("--mode", default="axis", choices=["axis", "heading"])
  ap.add_argument("--split", default="test", type=str)
  ap.add_argument("--city", default="new_york", type=str)
  ap.add_argument("--method", default="multitask", type=str)
  ap.add_argument("--loss", default="student", type=str)
  ap.add_argument("--decoder", default="mlp", type=str)
  ap.add_argument("--save_dir", default=f"{IMAGE_DRIVEN}/logs/", type=str)
  ap.add_argument("--out_dir", default=f"{REPO_ROOT}/audit", type=str)
  args = ap.parse_args()

  device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
  job = f"{args.save_dir}geo_{args.decoder}_{args.loss}_{args.method}"
  ckpt = sorted(
      glob.glob(f"{job}/lightning_logs/version_*/checkpoints/epoch*.ckpt"))[-1]
  model = LMM.load_from_checkpoint(ckpt, **vars(args))
  model.to(device).eval()

  ds = DTSDataset(args.split, city=args.city)
  inputs, targets = ds[args.idx]
  with torch.no_grad():
    road, angle, speed = model([x.unsqueeze(0).to(device) for x in inputs])

  mu = speed[0, 0].cpu().numpy()
  gt_road = targets[0].numpy() > 0
  overhead = np.transpose(inputs[0].numpy(), (1, 2, 0))

  if args.mode == "heading":
    ang = BIN_CENTERS[angle[0].argmax(0).cpu().numpy()]   # directed, [-pi, pi]
    hue = (ang + np.pi) / (2 * np.pi)
    legend = ["W", "S", "E", "N", "W"]
    otitle = "heading argmax"
  else:
    p = torch.softmax(angle[0], dim=0).cpu().numpy()
    c2 = np.tensordot(np.cos(2 * BIN_CENTERS), p, axes=(0, 0))
    s2 = np.tensordot(np.sin(2 * BIN_CENTERS), p, axes=(0, 0))
    ang = 0.5 * np.arctan2(s2, c2)                        # axis, [-pi/2, pi/2]
    hue = (ang + np.pi / 2) / np.pi
    legend = ["N-S", "NW-SE", "E-W", "NE-SW", "N-S"]
    otitle = "orientation axis"

  value = np.zeros_like(mu)
  if gt_road.sum() > 0:
    lo, hi = np.percentile(mu[gt_road], [5, 95])
    value = np.clip((mu - lo) / max(hi - lo, 1e-6), 0.0, 1.0)

  orient = hsv_to_rgb(np.stack([hue, np.ones_like(hue), np.ones_like(hue)], axis=-1))
  orient[~gt_road] = 1.0
  combined = hsv_to_rgb(np.stack([hue, np.ones_like(hue), value], axis=-1))
  combined[~gt_road] = 1.0

  os.makedirs(args.out_dir, exist_ok=True)
  fig, ax = plt.subplots(1, 4, figsize=(22, 5.6))
  ax[0].imshow(overhead)
  ax[0].set_title("overhead")
  ax[0].axis("off")

  ax[1].imshow(orient)
  ax[1].set_title(f"{otitle} (hue)")
  ax[1].axis("off")
  grad = hsv_to_rgb(np.stack([
      np.linspace(0, 1, 256)[None].repeat(16, 0),
      np.ones((16, 256)),
      np.ones((16, 256))
  ], axis=-1))
  cax = ax[1].inset_axes([0.0, -0.10, 1.0, 0.05])
  cax.imshow(grad, aspect="auto")
  cax.set_xticks(np.linspace(0, 255, 5))
  cax.set_xticklabels(legend)
  cax.set_yticks([])

  im2 = ax[2].imshow(np.where(gt_road, mu, np.nan), cmap="viridis")
  ax[2].set_title("speed $\\mu$ (km/h)")
  ax[2].axis("off")
  fig.colorbar(im2, ax=ax[2], fraction=0.046)

  ax[3].imshow(combined)
  ax[3].set_title(f"{otitle} (hue) + speed (brightness)")
  ax[3].axis("off")

  fig.tight_layout()
  out = f"{args.out_dir}/field_{args.mode}_{args.city}_{args.split}_{args.idx}.png"
  fig.savefig(out, dpi=150, bbox_inches="tight")
  print(f"[*] saved {out}  (road pixels: {int(gt_road.sum())})")


if __name__ == "__main__":
  main()

# Copyright © 2026.
"""Evaluate the two-way-road head (model trained with --bidir=True) on the test split.

Label (same as training, utils.bidir_mask): pixel on a two-way road = 1, one-way = 0,
off-road = ignored. Two-way = (u->v) and (v->u) both in the tile's geojson.
All numbers are on GT road pixels / GT segments (road detection is not evaluated here).

Reports
  pixel level   : F1 of each class (threshold 0.5), balanced accuracy, AUROC
  segment level : mean predicted probability over a segment's pixels -> two-way if > 0.5;
                  accuracy, F1 of each class, balanced accuracy
  reference     : "always two-way" accuracy (= share of two-way), so accuracy alone
                  is not over-read (~72% of segments are two-way)

Usage (from baselines/image-driven, GPU node):
  PYTHONPATH="$PWD" python ../../src/eval/bidir_eval.py \
      --save_dir ~/storage/traffic_modeling/logs_dino_nospm_resize_bidir/ --tag bidir --n_vis 5
Outputs: printed table, audit/bidir_eval/<tag>/summary.csv, vis_idx<k>.png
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

REPO_ROOT = Path(__file__).resolve().parents[2]
IMAGE_DRIVEN = REPO_ROOT / "baselines" / "image-driven"
sys.path.insert(0, str(IMAGE_DRIVEN))

from lmm import LMM  # noqa: E402
from data import DTSDataset  # noqa: E402

NBINS = 1000


def f1(tp, fp, fn):
  return 2 * tp / max(2 * tp + fp + fn, 1)


def scores(tp, fp, fn, tn):
  """two-way = positive. Returns dict of per-class F1, accuracy, balanced accuracy."""
  rec_two = tp / max(tp + fn, 1)
  rec_one = tn / max(tn + fp, 1)
  return dict(f1_two_way=f1(tp, fp, fn), f1_one_way=f1(tn, fn, fp),
              accuracy=(tp + tn) / max(tp + fp + fn + tn, 1),
              balanced_acc=(rec_two + rec_one) / 2,
              share_two_way=(tp + fn) / max(tp + fp + fn + tn, 1))


def auroc_from_hist(h_pos, h_neg):
  """exact up to the histogram binning: P(score_pos > score_neg) (+ ties / 2)."""
  cum_neg = np.cumsum(h_neg) - h_neg            # negatives strictly below each bin
  num = (h_pos * (cum_neg + 0.5 * h_neg)).sum()
  return float(num / max(h_pos.sum() * h_neg.sum(), 1))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--split", default="test", type=str)
  ap.add_argument("--city", default="new_york", type=str)
  ap.add_argument("--method", default="multitask", type=str)
  ap.add_argument("--loss", default="student", type=str)
  ap.add_argument("--decoder", default="cnn", type=str)
  ap.add_argument("--save_dir", required=True, type=str)
  ap.add_argument("--tag", default="bidir", type=str)
  ap.add_argument("--limit", default=None, type=int)
  ap.add_argument("--n_vis", default=5, type=int, help="save overlays for the first N")
  ap.add_argument("--out_dir", default=f"{REPO_ROOT}/audit/bidir_eval", type=str)
  args = ap.parse_args()

  out_dir = Path(args.out_dir) / args.tag
  os.makedirs(out_dir, exist_ok=True)

  device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
  job = f"{args.save_dir}geo_{args.decoder}_{args.loss}_{args.method}"
  ckpt = sorted(glob.glob(f"{job}/lightning_logs/version_*/checkpoints/epoch*.ckpt"))[-1]
  print(f"[*] checkpoint: {ckpt}")
  model = LMM.load_from_checkpoint(ckpt, method=args.method, loss=args.loss,
                                   decoder=args.decoder, save_dir=args.save_dir)
  if not getattr(model.net, "bidir", False):
    raise ValueError("this checkpoint has no bidir head (train with --bidir=True)")
  model.to(device).eval()

  ds = DTSDataset(args.split, full=True, city=args.city, bidir=True)
  rows = ds.df.drop_duplicates(subset="label_mask").index.to_numpy()  # label is time-free
  if args.limit:
    rows = rows[:args.limit]

  px = np.zeros(4, dtype=np.int64)               # tp, fp, fn, tn
  seg = np.zeros(4, dtype=np.int64)
  h_pos = np.zeros(NBINS, dtype=np.int64)
  h_neg = np.zeros(NBINS, dtype=np.int64)
  for k, idx in enumerate(rows):
    inputs, targets = ds[idx]
    lab = targets[7].numpy()
    road_id = targets[6].numpy()[0]
    with torch.no_grad():
      out = model([x.unsqueeze(0).to(device) for x in inputs])
    prob = torch.sigmoid(out[3][0, 0].float()).cpu().numpy()

    m = lab >= 0
    p, y = prob[m], lab[m]
    pred = p > 0.5
    px += [np.sum(pred & (y == 1)), np.sum(pred & (y == 0)),
           np.sum(~pred & (y == 1)), np.sum(~pred & (y == 0))]
    b = np.minimum((p * NBINS).astype(int), NBINS - 1)
    h_pos += np.bincount(b[y == 1], minlength=NBINS)
    h_neg += np.bincount(b[y == 0], minlength=NBINS)

    ids = road_id[m].astype(np.int64)
    s_sum = np.bincount(ids, weights=p)
    s_cnt = np.bincount(ids)
    s_lab = np.zeros(len(s_cnt), dtype=np.int64)
    s_lab[ids] = y                                  # constant within a segment
    have = s_cnt > 0
    s_pred = (s_sum[have] / s_cnt[have]) > 0.5
    s_y = s_lab[have] == 1
    seg += [np.sum(s_pred & s_y), np.sum(s_pred & ~s_y),
            np.sum(~s_pred & s_y), np.sum(~s_pred & ~s_y)]

    if k < args.n_vis:
      overhead = np.transpose(inputs[0].numpy(), (1, 2, 0)).clip(0, 1)
      gt = np.ones(lab.shape + (3,))
      gt[lab == 1] = (0.85, 0.15, 0.15)
      gt[lab == 0] = (0.15, 0.35, 0.85)
      fig, ax = plt.subplots(1, 3, figsize=(15, 5.3))
      ax[0].imshow(overhead)
      ax[0].set_title(f"idx {idx}")
      ax[1].imshow(gt, interpolation="nearest")
      ax[1].set_title("GT: red = two-way, blue = one-way")
      ax[2].imshow(np.ones(lab.shape), cmap="gray", vmin=0, vmax=1)
      im = ax[2].imshow(np.ma.masked_where(~m, prob), cmap="coolwarm", vmin=0, vmax=1,
                        interpolation="nearest")
      ax[2].set_title("predicted P(two-way) on GT road pixels")
      for a in ax:
        a.axis("off")
      fig.colorbar(im, ax=ax[2], fraction=0.046)
      fig.tight_layout()
      fig.savefig(out_dir / f"vis_idx{idx}.png", dpi=110)
      plt.close(fig)
    print(f"[{k + 1}/{len(rows)}]", end="\r")

  res_px = scores(*px)
  res_px["auroc"] = auroc_from_hist(h_pos, h_neg)
  res_seg = scores(*seg)
  print("\033[K", end="")
  print(f"=== {args.tag} | {args.split}/{args.city} | {len(rows)} tiles ===")
  print(f"pixels: {px.sum():,} GT road pixels | segments: {seg.sum():,}")
  table = pd.DataFrame({"pixel": res_px, "segment": res_seg}).round(4)
  print(table.to_string())
  print("(always-two-way baseline accuracy = share_two_way)")
  table.to_csv(out_dir / "summary.csv")
  print(f"[*] wrote {out_dir}")


if __name__ == "__main__":
  main()

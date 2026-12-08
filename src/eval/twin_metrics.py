# Copyright © 2026.
"""Twin-pair metrics on the WHOLE split (no figures): does the model separate the two
travel directions of a two-way road?

A twin = the two segments of one two-way road (opposite headings, parallel strips,
centroids < 30 px apart, similar size; same detector as visualize_twins.py). For every
test sample (tile + its fixed dow/hour) we keep the twins with GT speed on BOTH sides
and record, per pair:
  GT Δ   = GT(A)   - GT(B)
  pred Δ = pred(A) - pred(B)        pred = mean of mu over the segment's pixels
A = the smaller segment id (arbitrary, unrelated to direction or speed).

All summary metrics are independent of which side is called A (swapping A/B flips the
sign of both Δs, and every metric below is unchanged by that):
  mean |GT Δ|, mean |pred Δ|
  slope = Σ(GTΔ·predΔ) / Σ(GTΔ²)     least-squares line through the origin
          1 = sides fully separated, 0 = both sides predicted the same
  corr  = Σ(GTΔ·predΔ) / sqrt(Σ GTΔ² · Σ predΔ²)
  sign agreement = share of pairs with |GT Δ| > 3 km/h where sign(pred Δ) == sign(GT Δ)
                   (50% = coin flip); with a two-sided binomial test vs 50%
95% CIs: bootstrap over SAMPLES (tiles), since pairs in one tile are not independent.

Usage (from baselines/image-driven, on a GPU node):
  PYTHONPATH="$PWD" python ../../src/eval/twin_metrics.py \
      --decoder cnn --save_dir ~/storage/traffic_modeling/logs_dino_nospm_cnn/ --tag nospm
Writes <out_dir>/<tag>.csv (one row per twin pair) and prints the summary.
"""

import sys
import glob
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visualize_twins import (REPO_ROOT, BIN_C, load_geom, seg_table,  # noqa: E402
                             find_twins, gt_speeds)
from lmm import LMM  # noqa: E402
from data import DTSDataset  # noqa: E402
from nets.directional import speed_mean_var  # noqa: E402


def summarize(gd, pdlt):
  sxy, sxx, syy = (gd * pdlt).sum(), (gd ** 2).sum(), (pdlt ** 2).sum()
  big = np.abs(gd) > 3
  return dict(
      gt_abs=np.abs(gd).mean(), pred_abs=np.abs(pdlt).mean(),
      slope=sxy / sxx if sxx > 0 else np.nan,
      corr=sxy / np.sqrt(sxx * syy) if sxx > 0 and syy > 0 else np.nan,
      sign=(np.sign(gd[big]) == np.sign(pdlt[big])).mean() if big.any() else np.nan,
      n_big=int(big.sum()))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--split", default="test")
  ap.add_argument("--city", default="new_york")
  ap.add_argument("--method", default="multitask")
  ap.add_argument("--loss", default="student")
  ap.add_argument("--decoder", default="cnn")
  ap.add_argument("--save_dir", required=True)
  ap.add_argument("--tag", required=True)
  ap.add_argument("--limit", default=None, type=int)  # first N samples only (smoke test)
  ap.add_argument("--boot", default=2000, type=int)
  ap.add_argument("--out_dir", default=str(REPO_ROOT / "audit" / "twin_metrics"))
  args = ap.parse_args()

  out_dir = Path(args.out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  ds = DTSDataset(args.split, city=args.city)
  n = len(ds) if args.limit is None else min(args.limit, len(ds))

  device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
  job = f"{args.save_dir}geo_{args.decoder}_{args.loss}_{args.method}"
  ckpt = sorted(glob.glob(f"{job}/lightning_logs/version_*/checkpoints/epoch*.ckpt"))[-1]
  print(f"[*] checkpoint: {ckpt}")
  model = LMM.load_from_checkpoint(ckpt, method=args.method, loss=args.loss,
                                   decoder=args.decoder, save_dir=args.save_dir)
  model.to(device).eval()

  rows, n_with = [], 0
  for idx in range(n):
    road_id, abin = load_geom(ds, idx)
    gt, (dow, hour) = gt_speeds(ds, idx)
    pairs = [(a, b) for a, b in find_twins(seg_table(road_id, abin)) if a in gt and b in gt]
    if not pairs:                       # nothing to compare -> skip the forward pass
      print(f"[{idx + 1}/{n}] pairs so far: {len(rows)}", end="\r")
      continue
    n_with += 1
    inputs, _ = ds[idx]
    with torch.no_grad():
      _, _, speed = model([x.unsqueeze(0).to(device) for x in inputs])
    if speed.shape[-2:] != road_id.shape:
      speed = F.interpolate(speed, size=road_id.shape, mode="bilinear", align_corners=False)
    # scalar head: channel 0; directional head: each pixel at its segment's GT heading
    theta = torch.from_numpy(np.where(abin >= 0, BIN_C[np.clip(abin, 0, 15)], 0.0))
    mu, _ = speed_mean_var(model.net, speed, theta.float()[None, None].to(device))
    mu = mu[0, 0].float().cpu().numpy()

    flat = road_id.ravel()
    pred_seg = np.bincount(flat, weights=mu.ravel()) / np.maximum(np.bincount(flat), 1)
    for a, b in pairs:
      rows.append(dict(idx=idx, tile=str(tuple(ds.df["tile"][idx])), dow=dow, hour=hour,
                       a=a, b=b, gt_a=gt[a], gt_b=gt[b],
                       pred_a=float(pred_seg[a]), pred_b=float(pred_seg[b])))
    print(f"[{idx + 1}/{n}] pairs so far: {len(rows)}", end="\r")

  df = pd.DataFrame(rows)
  if df.empty:
    print("\n[!] no twin pairs with GT on both sides")
    return
  df.to_csv(out_dir / f"{args.tag}.csv", index=False)

  gd = (df["gt_a"] - df["gt_b"]).to_numpy()
  pdlt = (df["pred_a"] - df["pred_b"]).to_numpy()
  s = summarize(gd, pdlt)

  # bootstrap over samples (tiles): resample whole samples with replacement
  groups = [np.flatnonzero(df["idx"].to_numpy() == i) for i in df["idx"].unique()]
  rng = np.random.default_rng(0)
  boot = []
  for _ in range(args.boot):
    sel = np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))])
    boot.append(summarize(gd[sel], pdlt[sel]))
  ci = lambda k: np.nanpercentile([b[k] for b in boot], [2.5, 97.5])

  k_ok = int(round(s["sign"] * s["n_big"]))
  p_sign = stats.binomtest(k_ok, s["n_big"], 0.5).pvalue if s["n_big"] else np.nan

  print("\033[K", end="")
  print(f"\n=== {args.tag} | {args.split}/{args.city} ===")
  print(f"samples scanned: {n} | samples with >=1 comparable twin: {n_with} | twin pairs: {len(df)}")
  print(f"mean |GT Δ|   = {s['gt_abs']:.2f} km/h")
  print(f"mean |pred Δ| = {s['pred_abs']:.2f} km/h   95% CI [{ci('pred_abs')[0]:.2f}, {ci('pred_abs')[1]:.2f}]")
  print(f"slope         = {s['slope']:.3f}        95% CI [{ci('slope')[0]:.3f}, {ci('slope')[1]:.3f}]"
        "   (1 = sides separated, 0 = same)")
  print(f"corr          = {s['corr']:.3f}        95% CI [{ci('corr')[0]:.3f}, {ci('corr')[1]:.3f}]")
  print(f"sign agreement (|GT Δ| > 3, n={s['n_big']}) = {s['sign']:.1%}"
        f"   95% CI [{ci('sign')[0]:.1%}, {ci('sign')[1]:.1%}]   binomial p vs 50% = {p_sign:.3g}")
  print(f"[*] csv: {out_dir / (args.tag + '.csv')}")


if __name__ == "__main__":
  main()

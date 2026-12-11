# Copyright © 2026.
"""Calibration / reliability metrics for the image-driven Student's-t speed model.

Runs the released checkpoint over a DTS++ test split, reconstructs the per-segment
Student's-t predictive distribution (loc=mu, scale=sqrt(var), df=observation count),
and reports PIT, reliability/coverage and sharpness into audit/.
Usage: python src/eval/compute_calibration.py --city new_york
"""

import os
import sys
import glob
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from scipy import stats

# The vendored baseline is gitignored but present on the cluster; put it on the path
# so its modules (lmm, data, nets, utils) import exactly as they do in-tree.
REPO_ROOT = Path(__file__).resolve().parents[2]
IMAGE_DRIVEN = REPO_ROOT / "baselines" / "image-driven"
sys.path.insert(0, str(IMAGE_DRIVEN))

import utils  # noqa: E402
from lmm import LMM  # noqa: E402
from nets import ops  # noqa: E402
from nets.directional import heading_map, speed_mean_var  # noqa: E402
from data import DTSDataset  # noqa: E402


def parse_args():
  parser = argparse.ArgumentParser()
  parser.add_argument("--batch_size", default=2, type=int)
  parser.add_argument("--method", default="multitask", type=str)
  parser.add_argument("--loss", default="student", type=str)
  parser.add_argument("--decoder", default="mlp", type=str)
  parser.add_argument("--split", default="test", type=str)  # test | val
  parser.add_argument("--city", default="new_york", type=str)
  parser.add_argument("--dense", default=False, type=utils.boolean_string)
  parser.add_argument("--save_dir", default=f"{IMAGE_DRIVEN}/logs/", type=str)
  parser.add_argument("--out_dir", default=f"{REPO_ROOT}/audit", type=str)
  return parser.parse_args()


def collect_segments(model, loader, device, dense):
  """Forward the test set and return per-segment (mu, var, df, obs) as numpy arrays."""
  mu_all, var_all, df_all, obs_all = [], [], [], []
  for i, (inputs, targets) in enumerate(loader):
    inputs = [x.to(device) for x in inputs]
    targets = [x.to(device) for x in targets]
    _, tar_speed, tar_angle, tar_angle_bin, tar_count, tar_samp_id, tar_road_id = targets
    tar_id = tar_road_id if dense else tar_samp_id

    with torch.no_grad():
      out_speed = model(inputs)[2]  # (B, 2, H, W) scalar head; coeffs if directional; bidir models return a 4th output

    # scalar head: channels 0/1; directional head: evaluated at each segment's GT heading
    mu, var = speed_mean_var(model.net, out_speed, heading_map(tar_angle, tar_angle_bin))

    # Same aggregation the training loss uses, applied at inference (loss.py).
    mu_all.append(ops.aggregate(mu, tar_id).cpu().numpy())
    var_all.append((ops.aggregate(var, tar_id) + 1e-8).cpu().numpy())
    df_all.append(ops.aggregate(tar_count, tar_id).cpu().numpy())
    obs_all.append(ops.aggregate(tar_speed, tar_id).cpu().numpy())
    print(f"[{i + 1}/{len(loader)}]", end="\r")

  return (np.concatenate(mu_all), np.concatenate(var_all),
          np.concatenate(df_all), np.concatenate(obs_all))


def main():
  args = parse_args()
  assert args.loss == "student", "calibration needs the 2-channel Student's-t head"

  device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

  job_dir = f"{args.save_dir}geo_{args.decoder}_{args.loss}_{args.method}"
  ckpts = sorted(
      glob.glob(f"{job_dir}/lightning_logs/version_*/checkpoints/epoch*.ckpt"))
  if not ckpts:
    raise FileNotFoundError(f"no checkpoint under {job_dir}/lightning_logs/...")
  print(f"[*] checkpoint: {ckpts[-1]}")  # latest version
  model = LMM.load_from_checkpoint(ckpts[-1], **vars(args))
  model.to(device).eval()

  dts = DTSDataset(args.split, city=args.city, dense=args.dense)
  loader = DataLoader(dts, batch_size=args.batch_size, shuffle=False, num_workers=4)

  mu, var, df, obs = collect_segments(model, loader, device, args.dense)

  # Drop any degenerate segments before scoring.
  ok = np.isfinite(mu) & np.isfinite(var) & (var > 0) & np.isfinite(df) & (df > 0) & np.isfinite(obs)
  mu, var, df, obs = mu[ok], var[ok], df[ok], obs[ok]
  scale = np.sqrt(var)
  print(f"\n[*] scored segments: {len(mu)}")

  # PIT = predictive CDF at the observation; calibrated => uniform on [0,1].
  pit = stats.t.cdf((obs - mu) / scale, df=df)

  # Reliability: empirical coverage of central intervals vs nominal level.
  levels = np.round(np.arange(0.05, 1.0, 0.05), 2)
  emp_cov = np.array([
      np.mean((pit >= (1 - p) / 2) & (pit <= (1 + p) / 2)) for p in levels
  ])
  cov_gap = float(np.mean(np.abs(levels - emp_cov)))  # mean |nominal - empirical|

  # Sharpness: mean 90% central-interval width, and mean predictive std (df>2 only).
  width90 = 2.0 * scale * stats.t.ppf(0.95, df=df)
  with np.errstate(invalid="ignore", divide="ignore"):
    pred_std = scale * np.sqrt(np.where(df > 2, df / (df - 2), np.nan))

  lines = [
      f"city={args.city} dense={args.dense} segments={len(mu)}",
      f"PIT mean/std: {pit.mean():.4f} / {pit.std():.4f}  (ideal 0.5000 / {1 / np.sqrt(12):.4f})",
      f"coverage gap (mean |nominal-empirical|): {cov_gap:.4f}",
      f"sharpness: mean 90% width={np.nanmean(width90):.3f}  mean pred std={np.nanmean(pred_std):.3f}",
      "nominal  empirical",
  ]
  lines += [f"  {p:.2f}     {c:.4f}" for p, c in zip(levels, emp_cov)]
  report = "\n".join(lines)
  print(report)

  os.makedirs(args.out_dir, exist_ok=True)
  tag = f"{args.split}_{args.city}{'_dense' if args.dense else ''}"
  np.savez(os.path.join(args.out_dir, f"calibration_{tag}.npz"),
           mu=mu, var=var, df=df, obs=obs, pit=pit, levels=levels, emp_cov=emp_cov)
  with open(os.path.join(args.out_dir, f"calibration_{tag}.txt"), "w") as f:
    f.write(report + "\n")

  try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].hist(pit, bins=20, range=(0, 1), edgecolor="k")
    ax[0].axhline(len(pit) / 20, color="r", ls="--", label="uniform")
    ax[0].set_title("PIT histogram")
    ax[0].set_xlabel("PIT")
    ax[0].legend()
    ax[1].plot([0, 1], [0, 1], "k--", label="ideal")
    ax[1].plot(levels, emp_cov, "o-", label="model")
    ax[1].set_title("Reliability (central-interval coverage)")
    ax[1].set_xlabel("nominal coverage")
    ax[1].set_ylabel("empirical coverage")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, f"calibration_{tag}.png"), dpi=150)
    print(f"[*] saved plot: {args.out_dir}/calibration_{tag}.png")
  except Exception as e:
    print(f"[!] plot skipped: {e}")


if __name__ == "__main__":
  main()

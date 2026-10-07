# Copyright © 2026.
"""Post-hoc recalibration fit on val (by NLL), applied to test.
L1: sigma -> s*sigma (one global factor). L2: var -> a*var + b (scale + variance
floor b, a post-hoc stand-in for the two-level measurement/predictive split).
Reads the .npz arrays from compute_calibration.py; CPU-only, seconds.
Usage: python src/eval/recalibrate.py --val audit/calibration_val_new_york.npz --test audit/calibration_test_new_york.npz
"""

import os
import argparse
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.optimize import minimize_scalar, minimize

REPO_ROOT = Path(__file__).resolve().parents[2]
LEVELS = np.round(np.arange(0.05, 1.0, 0.05), 2)


def load(npz_path):
  d = np.load(npz_path)
  return d["mu"], d["var"], d["df"], d["obs"]


def nll(mu, scale, df, obs):
  return -np.mean(stats.t.logpdf(obs, df=df, loc=mu, scale=scale))


def coverage(mu, scale, df, obs):
  pit = stats.t.cdf((obs - mu) / scale, df=df)
  emp = np.array(
      [np.mean((pit >= (1 - p) / 2) & (pit <= (1 + p) / 2)) for p in LEVELS])
  gap = float(np.mean(np.abs(LEVELS - emp)))
  width90 = np.nanmean(2.0 * scale * stats.t.ppf(0.95, df=df))
  return pit, emp, gap, width90


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--val", default=f"{REPO_ROOT}/audit/calibration_val_new_york.npz")
  ap.add_argument("--test", default=f"{REPO_ROOT}/audit/calibration_test_new_york.npz")
  ap.add_argument("--out_dir", default=f"{REPO_ROOT}/audit")
  args = ap.parse_args()

  vmu, vvar, vdf, vobs = load(args.val)
  tmu, tvar, tdf, tobs = load(args.test)

  # L1: one global sigma scaling, fit on val by NLL.
  s = float(
      minimize_scalar(lambda s: nll(vmu, s * np.sqrt(vvar), vdf, vobs),
                      bounds=(0.1, 10.0), method="bounded").x)

  # L2: var -> a*var + b, fit (a, b) on val by NLL (L1 is the b=0 special case).
  res2 = minimize(lambda p: nll(vmu, np.sqrt(p[0] * vvar + p[1]), vdf, vobs),
                  x0=[s * s, 1.0], method="L-BFGS-B",
                  bounds=[(1e-4, 50.0), (0.0, 1e4)])
  a, b = float(res2.x[0]), float(res2.x[1])

  # Evaluate all three on test.
  variants = {
      "before": np.sqrt(tvar),
      "L1 (s)": s * np.sqrt(tvar),
      "L2 (a,b)": np.sqrt(a * tvar + b),
  }
  stats_by = {}
  pits = {}
  for name, scale in variants.items():
    pit, emp, gap, w90 = coverage(tmu, scale, tdf, tobs)
    stats_by[name] = (emp, gap, w90, nll(tmu, scale, tdf, tobs))
    pits[name] = pit

  lines = [
      f"val-fit  L1: s={s:.4f}    L2: a={a:.4f}  b={b:.4f}  (sqrt(b)={np.sqrt(b):.3f} km/h floor std)",
      "",
      f"{'variant':<10} {'NLL':>8} {'cov-gap':>8} {'90%width':>9}",
  ]
  for name, (emp, gap, w90, nll_v) in stats_by.items():
    lines.append(f"{name:<10} {nll_v:>8.4f} {gap:>8.4f} {w90:>9.3f}")
  lines.append("")
  lines.append(f"{'nominal':>7} {'before':>8} {'L1':>8} {'L2':>8}")
  for i, p in enumerate(LEVELS):
    e = [stats_by[n][0][i] for n in variants]
    lines.append(f"{p:>7.2f} {e[0]:>8.4f} {e[1]:>8.4f} {e[2]:>8.4f}")
  report = "\n".join(lines)
  print(report)

  os.makedirs(args.out_dir, exist_ok=True)
  with open(os.path.join(args.out_dir, "recalibration_new_york.txt"), "w") as f:
    f.write(report + "\n")

  try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot([0, 1], [0, 1], "k--", label="ideal")
    for name, (emp, gap, _, _) in stats_by.items():
      ax[0].plot(LEVELS, emp, "o-", label=f"{name} (gap {gap:.3f})")
    ax[0].set_title("Reliability: before / L1 / L2")
    ax[0].set_xlabel("nominal coverage")
    ax[0].set_ylabel("empirical coverage")
    ax[0].legend()
    for name, pit in pits.items():
      ax[1].hist(pit, bins=20, range=(0, 1), histtype="step", label=name)
    ax[1].axhline(len(tobs) / 20, color="r", ls="--", label="uniform")
    ax[1].set_title("PIT: before / L1 / L2")
    ax[1].set_xlabel("PIT")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "recalibration_new_york.png"), dpi=150)
    print(f"[*] saved plot: {args.out_dir}/recalibration_new_york.png")
  except Exception as e:
    print(f"[!] plot skipped: {e}")


if __name__ == "__main__":
  main()

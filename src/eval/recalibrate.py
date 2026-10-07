# Copyright © 2026.
"""Level-1 post-hoc recalibration: fit one global variance-scaling factor s on
val (by NLL), apply sigma -> s*sigma on test, and report coverage / sharpness /
NLL before vs after. Reads the .npz arrays saved by compute_calibration.py.
Usage: python src/eval/recalibrate.py --val audit/calibration_val_new_york.npz --test audit/calibration_test_new_york.npz
"""

import os
import argparse
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.optimize import minimize_scalar

REPO_ROOT = Path(__file__).resolve().parents[2]


def load(npz_path):
  d = np.load(npz_path)
  return d["mu"], d["var"], d["df"], d["obs"]


def nll(mu, var, df, obs, s):
  # Negative log-likelihood of a location-scale Student's-t with sigma scaled by s.
  return -np.mean(stats.t.logpdf(obs, df=df, loc=mu, scale=s * np.sqrt(var)))


def coverage(mu, var, df, obs, s):
  pit = stats.t.cdf((obs - mu) / (s * np.sqrt(var)), df=df)
  levels = np.round(np.arange(0.05, 1.0, 0.05), 2)
  emp = np.array(
      [np.mean((pit >= (1 - p) / 2) & (pit <= (1 + p) / 2)) for p in levels])
  gap = float(np.mean(np.abs(levels - emp)))
  return pit, levels, emp, gap


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--val", default=f"{REPO_ROOT}/audit/calibration_val_new_york.npz")
  ap.add_argument("--test", default=f"{REPO_ROOT}/audit/calibration_test_new_york.npz")
  ap.add_argument("--out_dir", default=f"{REPO_ROOT}/audit")
  args = ap.parse_args()

  vmu, vvar, vdf, vobs = load(args.val)
  tmu, tvar, tdf, tobs = load(args.test)

  # Fit the scaling factor on val by minimizing NLL (the loss).
  res = minimize_scalar(lambda s: nll(vmu, vvar, vdf, vobs, s),
                        bounds=(0.1, 10.0), method="bounded")
  s = float(res.x)

  # Evaluate on test, before (s=1) vs after (fitted s).
  pit0, levels, emp0, gap0 = coverage(tmu, tvar, tdf, tobs, 1.0)
  pit1, _, emp1, gap1 = coverage(tmu, tvar, tdf, tobs, s)
  nll0, nll1 = nll(tmu, tvar, tdf, tobs, 1.0), nll(tmu, tvar, tdf, tobs, s)
  width0 = np.nanmean(2.0 * np.sqrt(tvar) * stats.t.ppf(0.95, df=tdf))

  lines = [
      f"val-fitted s (NLL-optimal): {s:.4f}",
      f"TEST NLL           before={nll0:.4f}  after={nll1:.4f}",
      f"TEST coverage-gap  before={gap0:.4f}  after={gap1:.4f}",
      f"TEST 90% width     before={width0:.3f}  after={s * width0:.3f}",
      "nominal  emp_before  emp_after",
  ]
  lines += [
      f"  {p:.2f}     {a:.4f}      {b:.4f}"
      for p, a, b in zip(levels, emp0, emp1)
  ]
  report = "\n".join(lines)
  print(report)

  os.makedirs(args.out_dir, exist_ok=True)
  with open(os.path.join(args.out_dir, "recalibration_L1_new_york.txt"), "w") as f:
    f.write(report + "\n")

  try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot([0, 1], [0, 1], "k--", label="ideal")
    ax[0].plot(levels, emp0, "o-", label=f"before (gap {gap0:.3f})")
    ax[0].plot(levels, emp1, "s-", label=f"after s={s:.2f} (gap {gap1:.3f})")
    ax[0].set_title("Reliability: before vs after L1")
    ax[0].set_xlabel("nominal coverage")
    ax[0].set_ylabel("empirical coverage")
    ax[0].legend()
    ax[1].hist(pit0, bins=20, range=(0, 1), alpha=0.5, label="before")
    ax[1].hist(pit1, bins=20, range=(0, 1), alpha=0.5, label="after")
    ax[1].axhline(len(pit0) / 20, color="r", ls="--", label="uniform")
    ax[1].set_title("PIT: before vs after L1")
    ax[1].set_xlabel("PIT")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "recalibration_L1_new_york.png"), dpi=150)
    print(f"[*] saved plot: {args.out_dir}/recalibration_L1_new_york.png")
  except Exception as e:
    print(f"[!] plot skipped: {e}")


if __name__ == "__main__":
  main()

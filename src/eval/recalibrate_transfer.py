# Copyright © 2026.
"""Cross-domain calibration transfer: fit the L1 variance factor s on a source
city's val, then evaluate a target city's test under s=1 (raw), source-s
(transfer), and target-own-s. Shows whether an in-distribution calibration fix
generalizes across domains. Reads .npz from compute_calibration.py; CPU, seconds.
Usage: python src/eval/recalibrate_transfer.py   # defaults: NYC -> Cincinnati
"""

import os
import argparse
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.optimize import minimize_scalar

REPO_ROOT = Path(__file__).resolve().parents[2]
LEVELS = np.round(np.arange(0.05, 1.0, 0.05), 2)


def load(path):
  d = np.load(path)
  return d["mu"], d["var"], d["df"], d["obs"]


def nll(mu, scale, df, obs):
  return -np.mean(stats.t.logpdf(obs, df=df, loc=mu, scale=scale))


def fit_s(mu, var, df, obs):
  return float(
      minimize_scalar(lambda s: nll(mu, s * np.sqrt(var), df, obs),
                      bounds=(0.1, 20.0), method="bounded").x)


def evaluate(mu, var, df, obs, s):
  scale = s * np.sqrt(var)
  pit = stats.t.cdf((obs - mu) / scale, df=df)
  emp = np.array(
      [np.mean((pit >= (1 - p) / 2) & (pit <= (1 + p) / 2)) for p in LEVELS])
  gap = float(np.mean(np.abs(LEVELS - emp)))
  w90 = np.nanmean(2.0 * scale * stats.t.ppf(0.95, df=df))
  return pit, emp, gap, w90, nll(mu, scale, df, obs)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--source_val", default=f"{REPO_ROOT}/audit/calibration_val_new_york.npz")
  ap.add_argument("--target_val", default=f"{REPO_ROOT}/audit/calibration_val_cincinnati.npz")
  ap.add_argument("--target_test", default=f"{REPO_ROOT}/audit/calibration_test_cincinnati.npz")
  ap.add_argument("--label", default="nyc_to_cincinnati")
  ap.add_argument("--out_dir", default=f"{REPO_ROOT}/audit")
  args = ap.parse_args()

  smu, svar, sdf, sobs = load(args.source_val)
  tvmu, tvvar, tvdf, tvobs = load(args.target_val)
  mu, var, df, obs = load(args.target_test)

  s_src = fit_s(smu, svar, sdf, sobs)      # fit on source (NYC) val
  s_own = fit_s(tvmu, tvvar, tvdf, tvobs)  # fit on target's own (Cincinnati) val

  variants = {
      "raw (s=1)": 1.0,
      f"source s={s_src:.2f}": s_src,
      f"own s={s_own:.2f}": s_own,
  }
  results = {name: evaluate(mu, var, df, obs, s) for name, s in variants.items()}

  raw_pit = results["raw (s=1)"][0]
  lines = [
      f"transfer: {args.label}   (target test segments={len(mu)})",
      f"source-fit s = {s_src:.4f}    target-own s = {s_own:.4f}",
      f"target raw bias: mean(obs-mu) = {np.mean(obs - mu):.3f} km/h | "
      f"PIT mean = {raw_pit.mean():.4f} (0.5=unbiased; far from 0.5 => mu is biased, scaling can't fix)",
      "",
      f"{'variant':<16} {'NLL':>8} {'cov-gap':>8} {'90%width':>9}",
  ]
  for name, (_, _, gap, w90, nll_v) in results.items():
    lines.append(f"{name:<16} {nll_v:>8.4f} {gap:>8.4f} {w90:>9.3f}")
  lines.append("")
  lines.append(f"{'nominal':>7} " + " ".join(f"{n:>16}" for n in variants))
  for i, p in enumerate(LEVELS):
    lines.append(f"{p:>7.2f} " +
                 " ".join(f"{results[n][1][i]:>16.4f}" for n in variants))
  report = "\n".join(lines)
  print(report)

  os.makedirs(args.out_dir, exist_ok=True)
  with open(f"{args.out_dir}/recalibration_transfer_{args.label}.txt", "w") as f:
    f.write(report + "\n")

  try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot([0, 1], [0, 1], "k--", label="ideal")
    for name, (_, emp, gap, _, _) in results.items():
      ax[0].plot(LEVELS, emp, "o-", label=f"{name} (gap {gap:.3f})")
    ax[0].set_title(f"Reliability on target ({args.label})")
    ax[0].set_xlabel("nominal coverage")
    ax[0].set_ylabel("empirical coverage")
    ax[0].legend()
    for name, (pit, *_) in results.items():
      ax[1].hist(pit, bins=20, range=(0, 1), histtype="step", label=name)
    ax[1].axhline(len(obs) / 20, color="r", ls="--", label="uniform")
    ax[1].set_title("PIT on target")
    ax[1].set_xlabel("PIT")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(f"{args.out_dir}/recalibration_transfer_{args.label}.png", dpi=150)
    print(f"[*] saved plot: {args.out_dir}/recalibration_transfer_{args.label}.png")
  except Exception as e:
    print(f"[!] plot skipped: {e}")


if __name__ == "__main__":
  main()

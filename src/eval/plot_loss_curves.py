# Copyright © 2026.
"""Plot train/val loss curves from a run's TensorBoard event files.

Reads the scalars Lightning logged (train_loss_epoch, val_loss, val_mse, ...),
plots them vs. epoch, and prints where val_mse bottoms out -- so we can see
whether the 50 epochs actually helped or plateaued early.

Usage:
  python src/eval/plot_loss_curves.py \
    --save_dir ~/storage/traffic_modeling/logs_dino_cnn/ --decoder cnn
"""

import os
import glob
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing import event_accumulator


def load_scalars(logdir):
  """Return {tag: (steps, values)} merged across all event files under logdir."""
  files = sorted(glob.glob(f"{logdir}/**/events.out.tfevents.*", recursive=True))
  if not files:
    raise FileNotFoundError(f"no tfevents under {logdir}")
  print(f"[*] {len(files)} event file(s)")
  out = {}
  for fn in files:
    ea = event_accumulator.EventAccumulator(
        fn, size_guidance={event_accumulator.SCALARS: 0})
    ea.Reload()
    for tag in ea.Tags().get("scalars", []):
      ev = ea.Scalars(tag)
      s = [e.step for e in ev]
      v = [e.value for e in ev]
      if tag in out:
        ps, pv = out[tag]
        s, v = list(ps) + s, list(pv) + v
      out[tag] = (s, v)
  # sort each series by step
  for tag, (s, v) in out.items():
    order = np.argsort(s)
    out[tag] = (np.array(s)[order], np.array(v)[order])
  return out


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--save_dir", required=True, type=str)
  ap.add_argument("--decoder", default="mlp", type=str)
  ap.add_argument("--loss", default="student", type=str)
  ap.add_argument("--method", default="multitask", type=str)
  ap.add_argument("--out", default=None, type=str)
  ap.add_argument("--table", action="store_true",
                  help="print every logged point's loss values + save loss_table.csv")
  args = ap.parse_args()

  job = f"{args.save_dir}geo_{args.decoder}_{args.loss}_{args.method}"
  scalars = load_scalars(job)
  print("[*] available tags:", sorted(scalars.keys()))

  # Reconcile "epochs": train_loss_epoch is logged once per epoch, so its length
  # is the true epoch count. If val_mse has far more points, validation ran
  # multiple times per epoch (old config) or several runs were merged.
  n_tr = len(scalars["train_loss_epoch"][0]) if "train_loss_epoch" in scalars else 0
  n_val = len(scalars["val_mse"][0]) if "val_mse" in scalars else 0
  print(f"[*] train_loss_epoch points (true epochs): {n_tr}   val_mse points: {n_val}")
  if n_tr and n_val and abs(n_val - n_tr) > 1:
    print("    !! mismatch -> val logged multiple times per epoch OR merged runs; "
          "check how many event files / version_* dirs exist.")

  # Per-epoch dump: value at every logged point (step, losses, val RMSE) + CSV.
  if args.table:
    tags = [t for t in ["train_loss_epoch", "val_loss", "val_mse"] if t in scalars]
    steps = sorted(set().union(*[set(scalars[t][0]) for t in tags]))
    lut = {t: dict(zip(scalars[t][0], scalars[t][1])) for t in tags}
    print(f"\n{'step':>8}  " + "  ".join(f"{t:>16}" for t in tags) + f"  {'val_RMSE':>9}")
    import csv as _csv
    csv_path = f"{job}/loss_table.csv"
    with open(csv_path, "w", newline="") as fh:
      w = _csv.writer(fh)
      w.writerow(["step"] + tags + ["val_rmse"])
      for s in steps:
        vals = [lut[t].get(s, float("nan")) for t in tags]
        rmse = np.sqrt(lut["val_mse"][s]) if s in lut.get("val_mse", {}) else float("nan")
        print(f"{s:8d}  " + "  ".join(f"{v:16.4f}" for v in vals) + f"  {rmse:9.3f}")
        w.writerow([s] + [f"{v:.4f}" for v in vals] + [f"{rmse:.4f}"])
    print(f"[*] saved {csv_path}")

  # loss curves (train epoch-averaged vs val) + val_mse on a second axis
  fig, ax = plt.subplots(1, 2, figsize=(13, 5))

  for tag, style in [("train_loss_epoch", "-"), ("val_loss", "-")]:
    if tag in scalars:
      s, v = scalars[tag]
      ax[0].plot(s, v, style, label=tag)
  ax[0].set_title("loss")
  ax[0].set_xlabel("step")
  ax[0].set_ylabel("loss")
  ax[0].legend()
  ax[0].grid(alpha=0.3)

  if "val_mse" in scalars:
    s, v = scalars["val_mse"]
    ax[1].plot(s, v, "o-", ms=3, label="val_mse")
    i = int(np.argmin(v))
    ax[1].scatter([s[i]], [v[i]], c="r", zorder=5,
                  label=f"min {v[i]:.3f} @ step {int(s[i])}")
    ax[1].set_title("val_mse (RMSE = sqrt)")
    ax[1].set_xlabel("step")
    ax[1].legend()
    ax[1].grid(alpha=0.3)
    print(f"[*] val_mse: min {v[i]:.4f} (RMSE {np.sqrt(v[i]):.3f}) "
          f"at step {int(s[i])} of {int(s[-1])}  "
          f"({100 * s[i] / s[-1]:.0f}% through training)")
    # did the last 20% of training help?
    tail = v[s >= 0.8 * s[-1]]
    print(f"[*] last-20%-of-training best val_mse: {tail.min():.4f}  "
          f"(overall best {v[i]:.4f})  "
          f"-> {'still improving late' if tail.min() <= v[i] + 1e-9 else 'plateaued early'}")

  out = args.out or f"{job}/loss_curves.png"
  fig.tight_layout()
  fig.savefig(out, dpi=150, bbox_inches="tight")
  print(f"[*] saved {out}")


if __name__ == "__main__":
  main()

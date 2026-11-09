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
  args = ap.parse_args()

  job = f"{args.save_dir}geo_{args.decoder}_{args.loss}_{args.method}"
  scalars = load_scalars(job)
  print("[*] available tags:", sorted(scalars.keys()))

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

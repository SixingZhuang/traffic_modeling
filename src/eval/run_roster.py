# Copyright © 2026.
"""Roster / leaderboard across training runs, straight from TensorBoard logs.

For each run it reads the epoch-level val_mse (and train_mse) curves and reports:
best RMSE, the epoch it bottomed out, whether the last 20% of training still
helped (early-stop signal), the final RMSE, and the train/val gap (overfit).

Usage (one "label=save_dir=decoder" per run; ~ is expanded):
  python src/eval/run_roster.py \
    "CAFormer=~/storage/traffic_modeling/logs_train/=mlp" \
    "DINOv3+mlp=~/storage/traffic_modeling/logs_dino_nyc/=mlp" \
    "DINOv3+cnn=~/storage/traffic_modeling/logs_dino_cnn/=cnn"
"""

import os
import sys
import glob

import numpy as np
from tensorboard.backend.event_processing import event_accumulator


def load_scalar(job, tag):
  """Merge one scalar tag across all event files under job; return (steps, vals)."""
  files = sorted(glob.glob(f"{job}/**/events.out.tfevents.*", recursive=True))
  s, v = [], []
  for fn in files:
    ea = event_accumulator.EventAccumulator(
        fn, size_guidance={event_accumulator.SCALARS: 0})
    ea.Reload()
    if tag in ea.Tags().get("scalars", []):
      for e in ea.Scalars(tag):
        s.append(e.step)
        v.append(e.value)
  if not v:
    return None
  order = np.argsort(s)
  return np.array(s)[order], np.array(v)[order]


def first_tag(job, tags):
  for t in tags:
    r = load_scalar(job, t)
    if r is not None:
      return r
  return None


def analyze(label, save_dir, decoder):
  job = f"{os.path.expanduser(save_dir)}geo_{decoder}_student_multitask"
  val = first_tag(job, ["val_mse"])
  if val is None:
    return dict(label=label, err="no val_mse (check path/decoder)")
  _, vv = val
  n = len(vv)
  i = int(np.argmin(vv))
  tail = vv[int(0.8 * n):]
  verdict = "improving late" if tail.min() <= vv[i] + 1e-9 else "plateaued early"

  tr = first_tag(job, ["train_mse_epoch", "train_mse"])
  tr_final = np.sqrt(tr[1][-1]) if tr is not None else float("nan")

  return dict(
      label=label, decoder=decoder, epochs=n,
      best_rmse=np.sqrt(vv[i]), best_ep=i, pct=100.0 * i / max(n - 1, 1),
      final_rmse=np.sqrt(vv[-1]), train_rmse=tr_final,
      gap=np.sqrt(vv[-1]) - tr_final, verdict=verdict)


def main():
  specs = sys.argv[1:]
  if not specs:
    print(__doc__)
    sys.exit(1)

  rows = []
  for spec in specs:
    label, save_dir, decoder = spec.split("=")
    rows.append(analyze(label, save_dir, decoder))

  ok = [r for r in rows if "err" not in r]
  ok.sort(key=lambda r: r["best_rmse"])

  hdr = (f"{'run':16} {'dec':4} {'ep':>3} {'bestRMSE':>8} {'@ep':>5} "
         f"{'thru%':>6} {'finalRMSE':>9} {'trainRMSE':>9} {'gap':>6}  verdict")
  print(hdr)
  print("-" * len(hdr))
  for r in ok:
    print(f"{r['label']:16} {r['decoder']:4} {r['epochs']:3d} "
          f"{r['best_rmse']:8.3f} {r['best_ep']:5d} {r['pct']:6.0f} "
          f"{r['final_rmse']:9.3f} {r['train_rmse']:9.3f} {r['gap']:6.3f}  "
          f"{r['verdict']}")
  for r in rows:
    if "err" in r:
      print(f"{r['label']:16} !! {r['err']}")

  # also dump a CSV next to the repo for the report
  out = os.path.join(os.getcwd(), "run_roster.csv")
  with open(out, "w") as f:
    f.write("run,decoder,epochs,best_rmse,best_epoch,pct_through,"
            "final_rmse,train_rmse,gap,verdict\n")
    for r in ok:
      f.write(f"{r['label']},{r['decoder']},{r['epochs']},{r['best_rmse']:.4f},"
              f"{r['best_ep']},{r['pct']:.0f},{r['final_rmse']:.4f},"
              f"{r['train_rmse']:.4f},{r['gap']:.4f},{r['verdict']}\n")
  print(f"\n[*] saved {out}")


if __name__ == "__main__":
  main()

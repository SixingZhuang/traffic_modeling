# Copyright © Scott Workman. 2024.

import _init_paths

import torch
import torchmetrics
from torch.utils.data import DataLoader

import utils
from lmm import LMM
from nets import ops
from nets.directional import heading_map, speed_mean_var
from data import DTSDataset

import glob
import argparse
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--batch_size', default=2, type=int)
parser.add_argument('--method', default='multitask', type=str)
parser.add_argument('--loss', default='student', type=str)
parser.add_argument('--decoder', default='mlp', type=str)
parser.add_argument('--save_dir', default='../logs/', type=str)
parser.add_argument('--city', default='new_york', type=str)
parser.add_argument('--dense', default=False, type=utils.boolean_string)
parser.add_argument('--holdout', default=None, type=str)  # e.g. "3,9,15,21"
parser.add_argument('--holdout_field', default='hour', type=str)  # 'hour'|'dow'
args = parser.parse_args()

job_dir = "{}geo_{}_{}_{}".format(args.save_dir, args.decoder, args.loss,
                                  args.method)

if __name__ == "__main__":
  device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

  dts = DTSDataset('test',
                   city=args.city,
                   dense=args.dense,
                   holdout=args.holdout,
                   holdout_field=args.holdout_field,
                   holdout_invert=True)  # evaluate ONLY on held-out times
  dataset = DataLoader(dts,
                       batch_size=args.batch_size,
                       shuffle=False,
                       num_workers=4)

  ckpt_fname = sorted(glob.glob(
      f"{job_dir}/lightning_logs/version_*/checkpoints/epoch*.ckpt"))[-1]
  model = LMM.load_from_checkpoint(ckpt_fname, **vars(args))
  model.to(device)
  model.eval()

  # average speed of training set across time
  if args.city == "new_york":
    avg_speed_mph = 18.93318
  elif args.city == "cincinnati":
    avg_speed_mph = 31.51379
  else:
    raise ValueError
  avg_speed = avg_speed_mph * utils.MPH_TO_KMH

  # metrics
  mse = torchmetrics.MeanSquaredError().to(device)
  mae = torchmetrics.MeanAbsoluteError().to(device)
  mse_baseline = torchmetrics.MeanSquaredError().to(device)

  # helper for formatting
  f = lambda x: x.compute().cpu().numpy()

  for batch_idx, data in enumerate(dataset):
    inputs, targets = [[y.to(device) for y in x] for x in data]
    tar_road, tar_speed, tar_angle, tar_angle_bin, tar_count, tar_samp_id, tar_road_id = targets

    if args.dense:
      tar_id = tar_road_id
    else:
      tar_id = tar_samp_id

    with torch.no_grad():
      outputs = model(inputs)
      out_speed = outputs[2]  # (road, angle, speed[, bidir])

    if args.loss == "student":
      # scalar head: channel 0; directional head: mu at each segment's GT heading
      theta = heading_map(tar_angle, tar_angle_bin)
      out_speed, _ = speed_mean_var(model.net, out_speed, theta)

    # aggregation
    out_speed = ops.aggregate(out_speed, tar_id)
    tar_speed = ops.aggregate(tar_speed, tar_id)

    mse.update(out_speed, tar_speed)
    mae.update(out_speed, tar_speed)
    mse_baseline.update(
        torch.zeros_like(tar_speed, device=device) + avg_speed, tar_speed)

    template = "[{:4d}/{:4d}] MSE: {:.4f} MAE: {:.4f} MSE (baseline): {:.4f}"
    print(template.format(batch_idx + 1, len(dataset), f(mse), f(mae),
                          f(mse_baseline)),
          end='\r')

  r2 = 1.0 - (f(mse) / f(mse_baseline))

  print("\033[K", end='')
  print("MSE: {:.2f} RMSE: {:.2f} MAE: {:.2f} R2: {:.2f}".format(
      f(mse), np.sqrt(f(mse)), f(mae), r2),
        flush=True)

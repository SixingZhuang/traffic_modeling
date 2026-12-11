# Copyright © Scott Workman. 2024.

import torch
import lightning as L
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor, EarlyStopping

import utils
from lmm import LMM

import argparse

torch.set_float32_matmul_precision('high')

if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--seed", default=2, type=int)
  parser.add_argument('--batch_size', default=2, type=int)
  parser.add_argument('--save_dir', default='./logs/', type=str)
  parser.add_argument('--learning_rate', default=1e-4, type=float)
  parser.add_argument('--method', default='multitask', type=str)
  parser.add_argument('--loss', default='student', type=str)
  parser.add_argument('--decoder', default='mlp', type=str)
  parser.add_argument('--backbone', default='caformer', type=str)  # caformer|dinov3|dinov3_nospm
  parser.add_argument('--adapt', default=False, type=utils.boolean_string)
  parser.add_argument('--pretrain', default=None, type=str)
  parser.add_argument('--resume', default=None, type=str)
  parser.add_argument('--holdout', default=None, type=str)  # e.g. "3,9,15,21"
  parser.add_argument('--holdout_field', default='hour', type=str)  # 'hour'|'dow'
  parser.add_argument('--accumulate', default=8, type=int)  # grad accumulation
  parser.add_argument('--patience', default=4, type=int)  # early-stop patience (epochs)
  parser.add_argument('--max_epochs', default=20, type=int)  # hard cap
  # direction-resolved speed (plan §5B): Fourier series in heading
  parser.add_argument('--speed_head', default='scalar', type=str)  # scalar|fourier
  parser.add_argument('--fourier_order', default=2, type=int)  # mu: 2*order+1 coeffs
  parser.add_argument('--scale_order', default=0, type=int)  # var: 2*order+1 coeffs
  parser.add_argument('--speed_link', default='softplus', type=str)  # softplus|log
  # cnn decoder x2 upsampling: deconv (released ConvTranspose2d) | resize (bilinear+conv)
  parser.add_argument('--upsample', default='deconv', type=str)
  # two-way-road head (per-pixel BCE on GT road pixels; labels from geojson OSM nodes)
  parser.add_argument('--bidir', default=False, type=utils.boolean_string)
  args = parser.parse_args()

  L.seed_everything(args.seed, workers=True)

  if args.pretrain != None:
    model = LMM.load_from_checkpoint(args.pretrain, **vars(args), strict=False)
  else:
    model = LMM(**vars(args))

  if args.adapt == True:
    for name, param in model.named_parameters():
      if "context" not in name:
        param.requires_grad = False
      print(name, param.requires_grad)

  checkpoint_callback = ModelCheckpoint(monitor="val_mse",
                                        mode="min",
                                        save_last=True)
  lr_monitor_callback = LearningRateMonitor(logging_interval='step')
  early_stop_callback = EarlyStopping(monitor="val_loss",
                                      mode="min",
                                      patience=args.patience)

  job_dir = "{}geo_{}_{}_{}".format(args.save_dir, args.decoder, args.loss,
                                    args.method)
  logger = TensorBoardLogger(job_dir)

  trainer = L.Trainer(accelerator="gpu",
                      devices=1,
                      max_epochs=args.max_epochs,
                      logger=logger,
                      num_sanity_val_steps=1,
                      default_root_dir=job_dir,
                      callbacks=[checkpoint_callback, lr_monitor_callback,
                                 early_stop_callback],
                      profiler="simple",
                      precision="16-mixed",
                      accumulate_grad_batches=args.accumulate)
  trainer.fit(model, ckpt_path=args.resume)

# Copyright © Scott Workman. 2024.

import torch.nn as nn
import torch.nn.functional as F

import loss
from nets.base import *
from nets.context import ContextEncoder


def build_model(args):
  print("[*] building model from {}, {}, {}".format(args.method, args.loss,
                                                    args.decoder))
  method, objective, decoder = [args.method, args.loss, args.decoder]

  # direction-resolved speed head (plan §5B): 'scalar' = released head
  speed_head = None
  if getattr(args, "speed_head", "scalar") == "fourier":
    if objective != "student" or method != "multitask":
      raise ValueError("speed_head=fourier needs --loss=student --method=multitask")
    from nets.directional import FourierSpeedHead
    speed_head = FourierSpeedHead(order=getattr(args, "fourier_order", 2),
                                  scale_order=getattr(args, "scale_order", 0),
                                  link=getattr(args, "speed_link", "softplus"))
    print(f"[*] directional speed head: {speed_head}")

  if objective == "huber":
    criterion = loss.CombinedHuberLoss()
    num_outputs = 1
  elif objective == "student":
    criterion = loss.CombinedStudentTLoss(speed_head=speed_head)
    num_outputs = 2
  else:
    raise ValueError("Unknown objective function.")

  backbone = getattr(args, "backbone", "caformer")
  # old checkpoints have no 'upsample' hparam -> released transposed conv
  upsample = getattr(args, "upsample", "deconv")
  if upsample != "deconv" and (decoder != "cnn" or method != "multitask"):
    raise ValueError("--upsample only applies to --decoder=cnn --method=multitask")
  # two-way-road head: one extra output channel on the road decoder
  bidir = bool(getattr(args, "bidir", False))
  if bidir and (method != "multitask" or objective != "student"):
    raise ValueError("--bidir needs --method=multitask --loss=student")
  if bidir:
    criterion = loss.CombinedStudentTLoss(speed_head=speed_head, bidir=True)

  if method == "multitask":
    model = Multi(num_outputs, decoder, context="both", backbone=backbone,
                  speed_head=speed_head, upsample=upsample, bidir=bidir)
  elif method == "multitask_loc":
    model = Multi(num_outputs, decoder, context="location")
  elif method == "multitask_time":
    model = Multi(num_outputs, decoder, context="time")
  elif method == "multitask_image":
    model = Multi(num_outputs, decoder, context=None)
  elif method == "doubletask_road":
    model = Multi(num_outputs, decoder, context="both", task="road")
  elif method == "doubletask_angle":
    model = Multi(num_outputs, decoder, context="both", task="angle")
  elif method == "singletask":
    model = Single(num_outputs, decoder, context="both")
  elif method == "metadata":
    model = Metadata(num_outputs, context="both")
  elif method == "metadata_loc":
    model = Metadata(num_outputs, context="location")
  elif method == "metadata_time":
    model = Metadata(num_outputs, context="time")
  else:
    raise ValueError('Unknown method.')

  return model, criterion


class Multi(nn.Module):

  def __init__(self, num_outputs=1, decoder="mlp", context="both", task=None,
               backbone="caformer", speed_head=None, upsample="deconv", bidir=False):
    super().__init__()

    self.task = task
    # bidir=True: road decoder emits 2 channels [road, two-way]; forward returns 4
    self.bidir = bidir
    # speed_head=None: released scalar head (softplus applied here).
    # FourierSpeedHead: decoder emits raw Fourier coefficients; mu/var are formed
    # later at a heading (loss / eval), so NO softplus on them here.
    self.speed_head = speed_head
    if speed_head is not None:
      num_outputs = speed_head.channels
    if backbone == "dinov3":
      from nets.dinov3 import DinoEncoder
      self.encoder = DinoEncoder(context)
    elif backbone == "dinov3_nospm":
      # ablation: no SPM branch, encoder returns only [c3 64^2, c4 32^2]
      if decoder != "cnn":
        raise ValueError("backbone=dinov3_nospm returns 2 scales; use --decoder=cnn "
                         "(the SegFormer/mlp decoder needs 4 scales)")
      from nets.dinov3 import DinoEncoderNoSPM
      self.encoder = DinoEncoderNoSPM(context)
    else:
      self.encoder = Encoder(context)
    self.d = DecoderMulti([1 + int(bidir), 16, num_outputs], decoder_type=decoder,
                          upsample=upsample)

  def forward(self, inputs):
    features = self.encoder(inputs)
    _road, _angle, speed = self.d(features)

    bidir = None
    if self.bidir:
      _road, bidir = _road[:, :1], _road[:, 1:]   # bidir: raw logit [B,1,H,W]

    road = angle = None
    if self.task is None or self.task == "road":
      road = _road
    if self.task is None or self.task == "angle":
      angle = _angle

    if self.speed_head is None:
      speed = F.softplus(speed)          # Fourier head: raw coefficients
    if self.bidir:
      return road, angle, speed, bidir
    return road, angle, speed


class Single(nn.Module):

  def __init__(self, num_outputs=1, decoder="mlp", context="both"):
    super().__init__()

    self.encoder = Encoder(context)
    if decoder == "mlp":
      self.d = SegFormerDecoder(num_outputs)
    else:
      raise NotImplementedError

  def forward(self, inputs):
    features = self.encoder(inputs)
    speed = self.d(features)

    return None, None, F.softplus(speed)


class Metadata(nn.Module):

  def __init__(self, num_outputs=16, decoder="mlp", context="both"):
    super().__init__()

    self.context = context
    self.encoder = ContextEncoder(context)

    if decoder == "mlp":
      self.d = DecoderMetadata(num_outputs)
    else:
      raise NotImplementedError

  def forward(self, inputs):
    image, location, time = inputs
    if self.context == "both":
      features = self.encoder(location, time)
    elif self.context == "location":
      features = self.encoder(location, None)
    elif self.context == "time":
      features = self.encoder(None, time)
    else:
      raise ValueError('Unknown metadata.')

    speed = self.d(features)

    return None, None, F.softplus(speed)

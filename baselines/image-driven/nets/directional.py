# Copyright © 2026.
"""Direction-resolved Student's-t speed head (plan §5B / §6): speed as a truncated
Fourier series in travel heading theta.

The speed decoder emits Fourier coefficients instead of one (shift, var) pair:

    s_mu(theta)  = a0 + a1 cos(theta) + b1 sin(theta) + a2 cos(2 theta) + b2 sin(2 theta) + ...
    s_var(theta) = c0 (+ c1 cos(theta) + d1 sin(theta) ...)        # scale_order, default 0
    mu  = link(s_mu),  var = link(s_var)

link = softplus (default) or exp ("log" link, as written in the plan).
With softplus, order 0 is EXACTLY the released scalar head (softplus(channel 0),
softplus(channel 1)), so the directional model strictly nests the scalar one.

  * order 0: isotropic speed (what the scalar model predicts)
  * order 1: forward/backward asymmetry -- the anisotropy claim (Gate B)
  * order 2: two-lobed axis structure of a road

Heading convention: theta in [-pi, pi], 0 = East, counter-clockwise (same as the
dataset's l_angle and angle_bin; bin b centre = -pi + (2b+1) pi / 16).

Training: each pixel is evaluated at ITS segment's GT heading, then aggregated per
segment exactly as before (loss.CombinedStudentTLoss). Both travel directions of a
road share near-identical features, so one angular profile learns both directions
without needing to separate the two ~17 px strips spatially.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

K_BINS = 16


def bin_centers(device=None, dtype=torch.float32):
  b = torch.arange(K_BINS, device=device, dtype=dtype)
  return -math.pi + (2 * b + 1) * (math.pi / K_BINS)


def fourier_basis(theta, order):
  """theta [B,1,H,W] -> [B, 2*order+1, H, W]: [1, cos t, sin t, cos 2t, sin 2t, ...]."""
  feats = [torch.ones_like(theta)]
  for m in range(1, order + 1):
    feats += [torch.cos(m * theta), torch.sin(m * theta)]
  return torch.cat(feats, dim=1)


def heading_map(tar_angle, tar_angle_bin):
  """Per-pixel GT heading for evaluation: continuous l_angle where data.py kept it,
  otherwise the angle_bin centre (angle_bin is defined on every road pixel; l_angle
  is zeroed where a segment has no speed sample at the sampled time)."""
  centers = bin_centers(tar_angle.device, tar_angle.dtype)
  b = tar_angle_bin.long()
  if b.dim() == 3:
    b = b.unsqueeze(1)
  from_bin = centers[b.clamp(min=0)]
  theta = torch.where(tar_angle != 0, tar_angle, from_bin)
  return torch.where(b >= 0, theta, torch.zeros_like(theta))


class FourierSpeedHead(nn.Module):
  """No parameters (the coefficients come from the speed decoder); this module only
  turns coefficient maps into (mu, var) at given headings."""

  def __init__(self, order=2, scale_order=0, link="softplus"):
    super().__init__()
    if link not in ("softplus", "log"):
      raise ValueError(f"unknown speed_link {link!r}")
    self.order = int(order)
    self.scale_order = int(scale_order)
    self.link = link
    self.n_mu = 2 * self.order + 1
    self.n_var = 2 * self.scale_order + 1
    self.channels = self.n_mu + self.n_var

  def extra_repr(self):
    return f"order={self.order}, scale_order={self.scale_order}, link={self.link}"

  def _link(self, s):
    if self.link == "softplus":
      return F.softplus(s)
    return torch.exp(s.clamp(-10.0, 10.0))

  def evaluate(self, raw, theta):
    """raw [B,C,H,W] coefficients, theta [B,1,H,W] -> mu, var  [B,1,H,W]."""
    raw = raw.float()
    theta = theta.float()
    c_mu, c_var = raw[:, :self.n_mu], raw[:, self.n_mu:]
    s_mu = (c_mu * fourier_basis(theta, self.order)).sum(1, keepdim=True)
    s_var = (c_var * fourier_basis(theta, self.scale_order)).sum(1, keepdim=True)
    return self._link(s_mu), self._link(s_var)

  def field(self, raw):
    """Direction-resolved field at the 16 bin centres: mu, var [B,16,H,W]."""
    mus, vars_ = [], []
    for t in bin_centers(raw.device):
      theta = torch.full_like(raw[:, :1], float(t))
      m, v = self.evaluate(raw, theta)
      mus.append(m)
      vars_.append(v)
    return torch.cat(mus, 1), torch.cat(vars_, 1)

  def expected(self, raw, angle_logits):
    """Heading-unknown prediction: mixture over the orientation head's softmax.
    Returns mixture mean and variance [B,1,H,W]."""
    p = torch.softmax(angle_logits.float(), dim=1)
    mu_k, var_k = self.field(raw)
    mu = (p * mu_k).sum(1, keepdim=True)
    var = (p * (var_k + mu_k ** 2)).sum(1, keepdim=True) - mu ** 2
    return mu, var.clamp(min=1e-8)

  def order1(self, raw):
    """(a1, b1) maps and the order-1 amplitude sqrt(a1^2 + b1^2) [B,1,H,W].
    With the softplus link and speeds >> 1, mu(t) - mu(t+pi) ~= 2 (a1 cos t + b1 sin t)."""
    if self.order < 1:
      z = torch.zeros_like(raw[:, :1])
      return z, z, z
    a1, b1 = raw[:, 1:2].float(), raw[:, 2:3].float()
    return a1, b1, torch.sqrt(a1 ** 2 + b1 ** 2)


def speed_mean_var(net, out_speed, theta=None):
  """Uniform (mu, var) [B,1,H,W] for eval scripts, scalar or directional model.
  net: models.Multi (LMM.net). theta: per-pixel heading, required if directional."""
  head = getattr(net, "speed_head", None)
  if head is None:
    return out_speed[:, 0:1], out_speed[:, 1:2]
  if theta is None:
    raise ValueError("directional speed head needs a per-pixel heading (theta)")
  return head.evaluate(out_speed, theta)

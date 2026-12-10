# Copyright © 2026.
"""Where do the checkerboard / grid artifacts come from? Look inside the CNN decoder.

No retraining. For each test sample and each head (road / angle / speed) it traces the
U-Net (LinkNet) decoder stage by stage and reports three things:

  A. REAL INPUT   -- every intermediate feature map, full tile + zoom crop (nearest-
                     neighbour, so cells stay visible), PCA->RGB, plus a spectrum.
  B. CONST INPUT  -- the same decoder fed spatially CONSTANT encoder features (each
                     channel replaced by its spatial mean). The input then carries no
                     image / patch-grid information, so ANY periodic pattern in the
                     output is produced by the decoder itself (uneven overlap).
  C. WEIGHTS      -- per transposed conv: how unequal the kernel-weight sums are across
                     the stride phases (0 = perfectly balanced -> no checkerboard for a
                     constant input; ~1 = imbalance as large as the weights).

Numbers printed per stage (at that stage's own resolution):
  phase_imb  = spread of the 4 stride-2 phase means (even/odd rows x cols) divided by
               the spatial std of the map. ~0: no period-2 pattern at this stage.
               A period-2 pattern born at a 128^2 stage = period 16 px in the 1024 output.
  const_amp  = (CONST run only) interior std of the map / std of the same map on the
               real input. ~0: decoder adds no pattern; large: decoder-made artifact.

Spectrum panels: power vs period in OUTPUT pixels (1024 grid); dashed lines at
2/4/8/16/32 px. The first column shows the GT road mask spectrum as the "does the
rasterization itself have periodic structure?" control.

Usage (from baselines/image-driven, GPU node recommended; CPU works but is slow):
  PYTHONPATH="$PWD" python ../../src/eval/visualize_decoder_stages.py \
      --save_dir ~/storage/traffic_modeling/<logs_dir>/ --tag nospm --idx 0,1,2
Outputs: audit/decoder_stages/<tag>/idx<k>_<head>.png, idx<k>_<head>_const.png,
         stages.csv (all numbers), weights.csv
"""

import os
import sys
import glob
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

REPO_ROOT = Path(__file__).resolve().parents[2]
IMAGE_DRIVEN = REPO_ROOT / "baselines" / "image-driven"
sys.path.insert(0, str(IMAGE_DRIVEN))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lmm import LMM  # noqa: E402
from data import DTSDataset  # noqa: E402
from visualize_twins import load_geom  # noqa: E402

OUT = 1024
HEADS = {"road": "decoder1", "angle": "decoder2", "speed": "decoder3"}


# ----------------------------------------------------------------- tracing
@torch.no_grad()
def trace_decoder(dec, enc):
  """Mirror nets/base.py:Decoder.forward, recording every stage. Calls the decoder's
  own submodules, so changes INSIDE DecoderBlock are picked up automatically."""
  st = []
  if len(enc) == 4:
    e1, e2, e3, e4 = enc
  else:
    e3, e4 = enc
    e1 = e2 = None
  st.append(("enc e4", e4))
  st.append(("enc e3", e3))
  x = dec.decoder4(e4)
  st.append(("dec4 block", x))
  x = x + e3
  st.append(("dec4 + e3", x))
  x = dec.decoder3(x)
  st.append(("dec3 block", x))
  if e2 is not None:
    x = x + e2
    st.append(("dec3 + e2", x))
  x = dec.decoder2(x)
  st.append(("dec2 block", x))
  if e1 is not None:
    x = x + e1
    st.append(("dec2 + e1", x))
  x = dec.decoder1(x)
  st.append(("dec1 block", x))
  x = dec.finaldeconv1(x)
  st.append(("finaldeconv1", x))
  x = dec.finalconv2(dec.finalrelu1(x))
  x = dec.finalconv3(dec.finalrelu2(x))
  st.append(("head output", x))
  return [(n, t[0].float().cpu().numpy()) for n, t in st]


# ----------------------------------------------------------------- metrics
def even_crop(x):
  return x[:, : x.shape[1] // 2 * 2, : x.shape[2] // 2 * 2]


def phase_imbalance(x):
  """x [C,H,W]. Spread of the 4 stride-2 phase means / spatial std (channel-pooled)."""
  x = even_crop(x)
  ph = np.stack([x[:, i::2, j::2].mean((1, 2)) for i in (0, 1) for j in (0, 1)])  # [4,C]
  num = ph.var(0).mean()
  den = x.var((1, 2)).mean()
  return float(np.sqrt(num / max(den, 1e-12)))


def interior_std(x, frac=1 / 16):
  b = max(1, int(round(x.shape[1] * frac)))
  return float(x[:, b:-b, b:-b].std((1, 2)).mean())


def spectrum(x):
  """Channel-pooled power, marginalised onto the x and y frequency axes and averaged.
  Returns (period in OUTPUT px, power)."""
  x = even_crop(x)
  C, H, W = x.shape
  x = x - x.mean((1, 2), keepdims=True)
  win = np.outer(np.hanning(H), np.hanning(W))
  P = (np.abs(np.fft.rfft2(x * win)) ** 2).sum(0)          # [H, W//2+1]
  px = P.sum(0)                                            # marginal over fy -> fx
  py = np.fft.fftshift(P.sum(1))[H // 2:]                  # fy >= 0
  n = min(len(px), len(py))
  p = (px[:n] + py[:n]) / 2
  f = np.arange(n) / W                                     # cycles / stage-sample
  with np.errstate(divide="ignore"):
    period = (OUT / W) / f
  return period[1:], p[1:] / p[1:].sum()


def pca_rgb(x, rng):
  """x [C,H,W] -> [H,W,3] using the top-3 PCs (fit on a pixel subsample)."""
  C, H, W = x.shape
  if C < 3:
    g = x[0]
    lo, hi = np.percentile(g, [1, 99])
    g = np.clip((g - lo) / max(hi - lo, 1e-8), 0, 1)
    return np.stack([g] * 3, -1)
  X = x.reshape(C, -1).T
  mu = X.mean(0)
  sub = X[rng.choice(len(X), min(len(X), 20000), replace=False)] - mu
  _, _, Vt = np.linalg.svd(sub, full_matrices=False)
  Y = (X - mu) @ Vt[:3].T
  lo, hi = np.percentile(Y, [1, 99], axis=0)
  Y = np.clip((Y - lo) / np.maximum(hi - lo, 1e-8), 0, 1)
  return Y.reshape(H, W, 3)


def crop(img, cy, cx, half, H_out=OUT):
  """crop an [H,W,(3)] stage image at the box given in OUTPUT pixel coordinates."""
  s = img.shape[0] / H_out
  y0, y1 = int(np.floor((cy - half) * s)), int(np.ceil((cy + half) * s))
  x0, x1 = int(np.floor((cx - half) * s)), int(np.ceil((cx + half) * s))
  return img[max(y0, 0):y1, max(x0, 0):x1]


# ----------------------------------------------------------------- weights
def deconv_balance(dec):
  """Per ConvTranspose2d: imbalance of kernel-weight sums across stride phases.
  Output o = i*s - p + k, so tap k lands on phase (k - p) mod s (per axis)."""
  rows = []
  for name, m in dec.named_modules():
    if not isinstance(m, torch.nn.ConvTranspose2d):
      continue
    W = m.weight.detach().float().cpu()                    # [in, out, kh, kw]
    (sh, sw), (ph, pw) = m.stride, m.padding
    kh, kw = W.shape[-2:]
    sums = []
    for a in range(sh):
      for b in range(sw):
        ky = [k for k in range(kh) if (k - ph) % sh == a]
        kx = [k for k in range(kw) if (k - pw) % sw == b]
        sums.append(W[:, :, ky][:, :, :, kx].sum((-2, -1)))
    M = torch.stack(sums)                                  # [phases, in, out]
    imb = float((M - M.mean(0)).norm() / M.mean(0).norm().clamp_min(1e-12))
    rows.append(dict(layer=name, kernel=f"{kh}x{kw}", stride=f"{sh}", imbalance=imb))
  return rows


# ----------------------------------------------------------------- plotting
def plot(stages, overhead, road_gt, cy, cx, half, title, path, rng, numbers):
  n = len(stages) + 1
  fig, ax = plt.subplots(3, n, figsize=(2.6 * n, 8.2))
  # column 0: overhead + GT road (control)
  ax[0, 0].imshow(overhead)
  ax[0, 0].add_patch(plt.Rectangle((cx - half, cy - half), 2 * half, 2 * half,
                                   fill=False, ec="r", lw=1))
  ax[0, 0].set_title("overhead", fontsize=8)
  ax[1, 0].imshow(crop(road_gt.astype(float), cy, cx, half), cmap="gray",
                  interpolation="nearest")
  ax[1, 0].set_title("GT road (zoom)", fontsize=8)
  per, p = spectrum(road_gt[None].astype(float))
  ax[2, 0].loglog(per, p, lw=0.8, c="k")
  ax[2, 0].set_title("GT road spectrum", fontsize=8)

  for j, (name, x) in enumerate(stages, start=1):
    rgb = pca_rgb(x, rng)
    ax[0, j].imshow(rgb, interpolation="nearest")
    ax[0, j].set_title(f"{name}\n{x.shape[0]}@{x.shape[1]}²  {numbers[j - 1]}", fontsize=7)
    ax[1, j].imshow(crop(rgb, cy, cx, half), interpolation="nearest")
    per, p = spectrum(x)
    ax[2, j].loglog(per, p, lw=0.8)

  for j in range(n):
    ax[0, j].axis("off")
    ax[1, j].axis("off")
    a = ax[2, j]
    for q in (2, 4, 8, 16, 32):
      a.axvline(q, ls="--", lw=0.5, c="gray")
    a.set_xlim(OUT / 2, 1.8)                     # coarse (left) -> fine (right)
    a.set_xticks([32, 16, 8, 4, 2])
    a.set_xticklabels(["32", "16", "8", "4", "2"], fontsize=6)
    a.tick_params(which="both", labelsize=5)
    a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.set_xlabel("period (output px)", fontsize=6)
  fig.suptitle(title, fontsize=10)
  fig.tight_layout()
  fig.savefig(path, dpi=130)
  plt.close(fig)


# ----------------------------------------------------------------- main
def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--idx", default="0,1,2", type=str)
  ap.add_argument("--heads", default="road,angle,speed", type=str)
  ap.add_argument("--split", default="test", type=str)
  ap.add_argument("--city", default="new_york", type=str)
  ap.add_argument("--method", default="multitask", type=str)
  ap.add_argument("--loss", default="student", type=str)
  ap.add_argument("--decoder", default="cnn", type=str)
  ap.add_argument("--save_dir", required=True, type=str)
  ap.add_argument("--tag", default="model", type=str)
  ap.add_argument("--zoom", default=64, type=int, help="half-size of the zoom crop (px)")
  ap.add_argument("--out_dir", default=f"{REPO_ROOT}/audit/decoder_stages", type=str)
  args = ap.parse_args()

  out_dir = Path(args.out_dir) / args.tag
  os.makedirs(out_dir, exist_ok=True)
  ds = DTSDataset(args.split, full=True, city=args.city)
  rng = np.random.default_rng(0)

  device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
  job = f"{args.save_dir}geo_{args.decoder}_{args.loss}_{args.method}"
  ckpt = sorted(glob.glob(f"{job}/lightning_logs/version_*/checkpoints/epoch*.ckpt"))[-1]
  print(f"[*] checkpoint: {ckpt}")
  model = LMM.load_from_checkpoint(ckpt, method=args.method, loss=args.loss,
                                   decoder=args.decoder, save_dir=args.save_dir)
  model.to(device).eval()
  net = model.net
  heads = args.heads.split(",")

  # C. weights (input-independent)
  wrows = []
  print("\n[C] transposed-conv phase imbalance (0 = balanced)")
  for h in heads:
    for r in deconv_balance(getattr(net.d, HEADS[h])):
      r["head"] = h
      wrows.append(r)
      print(f"  {h:5s} {r['layer']:22s} k{r['kernel']} s{r['stride']}  {r['imbalance']:.3f}")
  pd.DataFrame(wrows).to_csv(out_dir / "weights.csv", index=False)

  srows = []
  for idx in [int(i) for i in args.idx.split(",")]:
    inputs, _ = ds[idx]
    road_id, _ = load_geom(ds, idx)
    road_gt = road_id > 0
    overhead = np.transpose(inputs[0].numpy(), (1, 2, 0)).clip(0, 1)
    ys, xs = np.nonzero(road_gt)
    if len(ys):   # zoom on the road pixel closest to the tile centre
      k = np.argmin((ys - OUT / 2) ** 2 + (xs - OUT / 2) ** 2)
      cy, cx = int(ys[k]), int(xs[k])
    else:
      cy = cx = OUT // 2
    cy = min(max(cy, args.zoom), OUT - args.zoom)
    cx = min(max(cx, args.zoom), OUT - args.zoom)

    with torch.no_grad():
      enc = net.encoder([x.unsqueeze(0).to(device) for x in inputs])
      enc_c = [e.mean((2, 3), keepdim=True).expand_as(e).contiguous() for e in enc]

    for h in heads:
      dec = getattr(net.d, HEADS[h])
      real = trace_decoder(dec, enc)
      const = trace_decoder(dec, enc_c)
      nums_r, nums_c = [], []
      print(f"\n[idx {idx} | {h}]  stage: phase_imb(real)  phase_imb(const)  const_amp")
      for (name, xr), (_, xc) in zip(real, const):
        pr, pc = phase_imbalance(xr), phase_imbalance(xc)
        amp = interior_std(xc) / max(interior_std(xr), 1e-12)
        print(f"  {name:14s} {xr.shape[0]:4d}@{xr.shape[1]:4d}²  "
              f"{pr:6.3f}   {pc:6.3f}   {amp:6.3f}")
        srows.append(dict(idx=idx, head=h, stage=name, C=xr.shape[0], res=xr.shape[1],
                          phase_imb_real=pr, phase_imb_const=pc, const_amp=amp))
        nums_r.append(f"φ={pr:.2f}")
        nums_c.append(f"amp={amp:.2f}")
      plot(real, overhead, road_gt, cy, cx, args.zoom,
           f"{args.tag} | idx {idx} | {h} head | REAL input",
           out_dir / f"idx{idx}_{h}.png", rng, nums_r)
      plot(const, overhead, road_gt, cy, cx, args.zoom,
           f"{args.tag} | idx {idx} | {h} head | CONSTANT encoder input "
           f"(any pattern = made by the decoder)",
           out_dir / f"idx{idx}_{h}_const.png", rng, nums_c)

  df = pd.DataFrame(srows)
  df.to_csv(out_dir / "stages.csv", index=False)
  print("\n[*] mean over samples:")
  print(df.groupby(["head", "stage"], sort=False)[
      ["phase_imb_real", "phase_imb_const", "const_amp"]].mean().round(3).to_string())
  print(f"\n[*] wrote {out_dir}")


if __name__ == "__main__":
  main()

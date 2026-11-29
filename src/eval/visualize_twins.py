# Copyright © 2026.
"""Visual re-check: does the model separate the two travel directions of a road?

Picks N random test samples (fixed seed, distinct tiles) that contain at least one
TWIN pair -- two opposite-direction parallel strips of one road -- with GT speed on
BOTH sides at the sample's (dow, hour). For each sample, saves a 3x4 PNG:

  row 1 (full tile): overhead (+zoom box) | GT speed per segment |
                     predicted speed, segment mean (what the loss sees) | predicted mu per pixel
  row 2 (full tile): GT heading (angle_bin) | predicted heading (argmax) | twin table | legend
  row 3 (zoom on the twin with the largest GT |delta|): overhead | GT | pred seg mean | pred mu

GT and predictions share one colour scale per tile. At the end it prints, over all
selected samples, how predicted twin differences track GT differences:
slope ~1 -> the two sides are separated; slope ~0 -> both sides predicted the same.

Selection depends only on (split, city, seed, n), NOT on the model, so running it for
several checkpoints gives the same tiles -> direct comparison.

Usage (from baselines/image-driven, on a GPU node):
  PYTHONPATH="$PWD" python ../../src/eval/visualize_twins.py \
      --decoder cnn --save_dir ~/storage/traffic_modeling/logs_dino_adapt_cnn/ --tag dino_spm
"""

import os
import sys
import glob
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb
from matplotlib.patches import Rectangle

REPO_ROOT = Path(__file__).resolve().parents[2]
IMAGE_DRIVEN = REPO_ROOT / "baselines" / "image-driven"
sys.path.insert(0, str(IMAGE_DRIVEN))

import sparse  # noqa: E402
from lmm import LMM  # noqa: E402
from data import DTSDataset  # noqa: E402
from nets.directional import speed_mean_var  # noqa: E402

MPH2KMH = 1.609344
BIN_C = -np.pi + (2 * np.arange(16) + 1) * (np.pi / 16)   # bin centres (rad), 0=E, CCW


# ----------------------------------------------------------------- geometry helpers
def adiff(a, b):
  return abs((a - b + 180) % 360 - 180)


def load_geom(ds, idx):
  """road_id (all road segments) and angle_bin (0..15, -1 invalid) straight from the
  label mask -- no image load, so scanning candidates is cheap."""
  mask = sparse.load_npz(ds.df["label_mask"][idx]).todense()
  sl = [x.squeeze() for x in np.array_split(mask, 6, axis=2)]
  return sl[1].astype(int), (sl[5] - 1).astype(int)


def seg_table(road_id, abin):
  ids = np.unique(road_id)
  seg = {}
  for i in ids[ids > 0]:
    m = road_id == i
    b = abin[m]
    b = b[b >= 0]
    ys, xs = np.nonzero(m)
    d = (float(np.degrees(np.arctan2(np.sin(BIN_C[b]).mean(), np.cos(BIN_C[b]).mean())))
         if len(b) else np.nan)
    seg[int(i)] = dict(npix=int(m.sum()), dir=d, cy=float(ys.mean()), cx=float(xs.mean()))
  return seg


def find_twins(seg):
  """opposite direction (>=160 deg), similar size, centroids < 30 px apart."""
  L = sorted(seg)
  out = []
  for a in range(len(L)):
    for b in range(a + 1, len(L)):
      A, B = seg[L[a]], seg[L[b]]
      if np.isnan(A["dir"]) or np.isnan(B["dir"]) or adiff(A["dir"], B["dir"]) < 160:
        continue
      cd = float(np.hypot(A["cy"] - B["cy"], A["cx"] - B["cx"]))
      r = A["npix"] / max(B["npix"], 1)
      if cd < 30 and 0.6 < r < 1.67:
        out.append((L[a], L[b]))
  return out


def gt_speeds(ds, idx):
  """{segment id: GT speed km/h} at this sample's (dow, hour)."""
  sp = pd.read_csv(ds.df["label_speed"][idx])
  dow, hour = int(ds.df["dow"][idx]), int(ds.df["hour"][idx])
  r = sp[(sp["dow"] == dow) & (sp["hour"] == hour)]
  return {int(i): float(v) * MPH2KMH for i, v in zip(r["id"], r["speed_mph_mean"])}, (dow, hour)


# ----------------------------------------------------------------- drawing helpers
def show_speed(ax, val, road_id, vmin, vmax, title):
  base = np.ones(road_id.shape + (3,))
  base[road_id > 0] = 0.85                       # road without a value -> light grey
  ax.imshow(base, interpolation="nearest")
  im = ax.imshow(np.ma.masked_invalid(val), cmap="viridis", vmin=vmin, vmax=vmax,
                 interpolation="nearest")
  ax.set_title(title, fontsize=10)
  ax.axis("off")
  return im


def heading_rgb(bins, valid):
  hue = (BIN_C[np.clip(bins, 0, 15)] + np.pi) / (2 * np.pi)
  rgb = hsv_to_rgb(np.stack([hue, np.ones_like(hue), np.ones_like(hue)], -1))
  rgb[~valid] = 1.0
  return rgb


# ----------------------------------------------------------------- main
def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--n", default=10, type=int)
  ap.add_argument("--seed", default=0, type=int)
  ap.add_argument("--idx", default=None, type=str, help="comma list; overrides random pick")
  ap.add_argument("--split", default="test", type=str)
  ap.add_argument("--city", default="new_york", type=str)
  ap.add_argument("--method", default="multitask", type=str)
  ap.add_argument("--loss", default="student", type=str)
  ap.add_argument("--decoder", default="cnn", type=str)
  ap.add_argument("--save_dir", required=True, type=str)
  ap.add_argument("--tag", default="model", type=str)
  ap.add_argument("--zoom", default=96, type=int, help="half-size of the zoom crop (px)")
  ap.add_argument("--out_dir", default=f"{REPO_ROOT}/audit/twin_viz", type=str)
  args = ap.parse_args()

  out_dir = Path(args.out_dir) / args.tag
  os.makedirs(out_dir, exist_ok=True)
  ds = DTSDataset(args.split, full=True, city=args.city)

  # ---------------- pick samples (model-independent) ----------------
  geom_cache = {}

  def geom(idx):
    tile = tuple(ds.df["tile"][idx])
    if tile not in geom_cache:
      road_id, abin = load_geom(ds, idx)
      seg = seg_table(road_id, abin)
      geom_cache[tile] = (road_id, abin, seg, find_twins(seg))
    return geom_cache[tile]

  if args.idx:
    chosen = [int(i) for i in args.idx.split(",")]
  else:
    order = np.random.default_rng(args.seed).permutation(len(ds))
    chosen, seen, scanned = [], set(), 0
    for idx in order:
      scanned += 1
      tile = tuple(ds.df["tile"][idx])
      if tile in seen:
        continue
      _, _, _, twins = geom(idx)
      gt, _ = gt_speeds(ds, idx)
      if not any(a in gt and b in gt for a, b in twins):
        continue
      seen.add(tile)
      chosen.append(int(idx))
      if len(chosen) == args.n:
        break
    print(f"[*] scanned {scanned} samples -> picked {len(chosen)}: {chosen}")

  # ---------------- model ----------------
  device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
  job = f"{args.save_dir}geo_{args.decoder}_{args.loss}_{args.method}"
  ckpt = sorted(glob.glob(f"{job}/lightning_logs/version_*/checkpoints/epoch*.ckpt"))[-1]
  print(f"[*] checkpoint: {ckpt}")
  model = LMM.load_from_checkpoint(ckpt, method=args.method, loss=args.loss,
                                   decoder=args.decoder, save_dir=args.save_dir)
  model.to(device).eval()

  rows = []
  for k, idx in enumerate(chosen):
    road_id, abin, seg, twins = geom(idx)
    gt, (dow, hour) = gt_speeds(ds, idx)
    inputs, _ = ds[idx]
    with torch.no_grad():
      _, angle, speed = model([x.unsqueeze(0).to(device) for x in inputs])
    if speed.shape[-2:] != road_id.shape:
      speed = F.interpolate(speed, size=road_id.shape, mode="bilinear", align_corners=False)
      angle = F.interpolate(angle, size=road_id.shape, mode="bilinear", align_corners=False)
    # scalar head: channel 0. directional head: each road pixel queried at its own
    # segment's GT heading (angle_bin centre; angle_bin is defined on all road pixels)
    theta = torch.from_numpy(np.where(abin >= 0, BIN_C[np.clip(abin, 0, 15)], 0.0))
    theta = theta.float()[None, None].to(device)
    mu_t, _ = speed_mean_var(model.net, speed, theta)
    mu = mu_t[0, 0].float().cpu().numpy()
    ang = angle[0].argmax(0).cpu().numpy()
    overhead = np.transpose(inputs[0].numpy(), (1, 2, 0)).clip(0, 1)

    # per-segment predicted mean (same aggregation as the loss)
    flat = road_id.ravel()
    sums = np.bincount(flat, weights=mu.ravel())
    cnts = np.bincount(flat)
    pred_seg = sums / np.maximum(cnts, 1)
    gt_key = np.full(len(pred_seg), np.nan)
    for i, v in gt.items():
      if i < len(gt_key):
        gt_key[i] = v

    road = road_id > 0
    gt_map = np.where(road, gt_key[road_id], np.nan)
    pseg_map = np.where(road, pred_seg[road_id], np.nan)
    mu_map = np.where(road, mu, np.nan)

    vals = [v for v in gt.values()] + [pred_seg[i] for i in seg]
    vmin, vmax = np.percentile(vals, [2, 98])

    # twins with GT on both sides
    tw = []
    for a, b in twins:
      if a in gt and b in gt:
        rec = dict(idx=idx, tile=str(tuple(ds.df["tile"][idx])), dow=dow, hour=hour,
                   a=a, b=b, gt_a=gt[a], gt_b=gt[b], pred_a=pred_seg[a], pred_b=pred_seg[b])
        tw.append(rec)
        rows.append(rec)
    if tw:
      focus = max(tw, key=lambda r: abs(r["gt_a"] - r["gt_b"]))
      A, B = seg[focus["a"]], seg[focus["b"]]
      cy, cx = int((A["cy"] + B["cy"]) / 2), int((A["cx"] + B["cx"]) / 2)
    else:   # only possible with --idx: no comparable twin, zoom on the tile centre
      focus = dict(a=-1, b=-1, gt_a=np.nan, gt_b=np.nan, pred_a=np.nan, pred_b=np.nan)
      cy, cx = road_id.shape[0] // 2, road_id.shape[1] // 2
    h = args.zoom
    H, W = road_id.shape
    y0, x0 = min(max(cy - h, 0), H - 2 * h), min(max(cx - h, 0), W - 2 * h)
    cs = (slice(y0, y0 + 2 * h), slice(x0, x0 + 2 * h))

    # ---------------- figure ----------------
    fig, ax = plt.subplots(3, 4, figsize=(20, 15.5))
    ax[0, 0].imshow(overhead)
    ax[0, 0].add_patch(Rectangle((x0, y0), 2 * h, 2 * h, fill=False, ec="red", lw=2))
    ax[0, 0].set_title("overhead (red = zoom)", fontsize=10)
    ax[0, 0].axis("off")
    show_speed(ax[0, 1], gt_map, road_id, vmin, vmax, "GT speed per segment (grey = no GT now)")
    show_speed(ax[0, 2], pseg_map, road_id, vmin, vmax, "pred speed, segment mean")
    im = show_speed(ax[0, 3], mu_map, road_id, vmin, vmax, "pred mu per pixel")
    fig.colorbar(im, ax=ax[0, 3], fraction=0.046, label="km/h")

    ax[1, 0].imshow(heading_rgb(abin, abin >= 0), interpolation="nearest")
    ax[1, 0].set_title("GT heading (angle_bin)", fontsize=10)
    ax[1, 0].axis("off")
    ax[1, 1].imshow(heading_rgb(ang, road), interpolation="nearest")
    ax[1, 1].set_title("pred heading (argmax, on road pixels)", fontsize=10)
    ax[1, 1].axis("off")

    lines = [f"{'twin':>11} {'GT a/b':>13} {'GTΔ':>6} {'pred a/b':>13} {'predΔ':>6}"]
    for r in sorted(tw, key=lambda r: -abs(r["gt_a"] - r["gt_b"]))[:14]:
      lines.append(f"{r['a']:>4}/{r['b']:<6} {r['gt_a']:5.1f}/{r['gt_b']:<6.1f} "
                   f"{r['gt_a'] - r['gt_b']:6.1f} {r['pred_a']:5.1f}/{r['pred_b']:<6.1f} "
                   f"{r['pred_a'] - r['pred_b']:6.1f}")
    ax[1, 2].text(0.0, 1.0, "\n".join(lines), family="monospace", fontsize=9, va="top")
    ax[1, 2].set_title("twins with GT on both sides (km/h)", fontsize=10)
    ax[1, 2].axis("off")
    grad = hsv_to_rgb(np.stack([np.linspace(0, 1, 256)[None].repeat(20, 0),
                                np.ones((20, 256)), np.ones((20, 256))], -1))
    ax[1, 3].imshow(grad, extent=[-180, 180, 0, 40], aspect="auto")
    ax[1, 3].set_yticks([])
    ax[1, 3].set_xticks([-180, -90, 0, 90, 180])
    ax[1, 3].set_xticklabels(["W", "S", "E", "N", "W"])
    ax[1, 3].set_title("heading hue", fontsize=10)

    ax[2, 0].imshow(overhead[cs])
    ax[2, 0].set_title(f"zoom: twin {focus['a']}/{focus['b']}", fontsize=10)
    ax[2, 0].axis("off")
    show_speed(ax[2, 1], gt_map[cs], road_id[cs], vmin, vmax,
               f"GT  {focus['gt_a']:.1f} / {focus['gt_b']:.1f}")
    show_speed(ax[2, 2], pseg_map[cs], road_id[cs], vmin, vmax,
               f"pred seg  {focus['pred_a']:.1f} / {focus['pred_b']:.1f}")
    show_speed(ax[2, 3], mu_map[cs], road_id[cs], vmin, vmax, "pred mu per pixel")

    fig.suptitle(f"{args.tag} | idx {idx} tile {tuple(ds.df['tile'][idx])} | dow {dow} hour {hour}",
                 fontsize=13)
    fig.tight_layout()
    out = out_dir / f"twin_{k:02d}_idx{idx}.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"[{k + 1}/{len(chosen)}] saved {out}  ({len(tw)} twins with GT on both sides)")

  # ---------------- summary ----------------
  df = pd.DataFrame(rows)
  if df.empty:
    print("\n[!] no twin pairs with GT on both sides among the chosen samples")
    return
  df.to_csv(out_dir / "twins.csv", index=False)
  gd = (df["gt_a"] - df["gt_b"]).to_numpy()
  pdlt = (df["pred_a"] - df["pred_b"]).to_numpy()
  print(f"\n=== {args.tag}: {len(df)} twin pairs with GT on both sides ===")
  print(f"mean |GT Δ| = {np.abs(gd).mean():.2f} km/h   mean |pred Δ| = {np.abs(pdlt).mean():.2f} km/h")
  if len(df) > 2 and gd.std() > 0:
    slope = float(np.cov(gd, pdlt)[0, 1] / gd.var(ddof=1))
    print(f"corr(GT Δ, pred Δ) = {np.corrcoef(gd, pdlt)[0, 1]:.2f}   slope = {slope:.2f}"
          "   (1 = sides fully separated, 0 = both sides predicted the same)")
    big = np.abs(gd) > 3
    if big.any():
      print(f"sign agreement where |GT Δ| > 3 km/h: {(np.sign(gd[big]) == np.sign(pdlt[big])).mean():.0%}"
            f"  (n={big.sum()})")
  print(f"[*] csv: {out_dir / 'twins.csv'}")


if __name__ == "__main__":
  main()

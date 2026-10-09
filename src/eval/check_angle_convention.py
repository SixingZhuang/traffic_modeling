# Copyright © 2026.
"""Determine the angle convention of the mask's l_angle by comparing it, per
directed road segment, to the segment's geometric bearing from the geojson
(start -> end node, in web-mercator easting/northing). Prints which frame/sign
matches and the zero-point offset. Usage: python src/eval/check_angle_convention.py --idx 0
"""

import sys
import argparse
from pathlib import Path

import numpy as np
import sparse
import geopandas as gpd

REPO_ROOT = Path(__file__).resolve().parents[2]
IMAGE_DRIVEN = REPO_ROOT / "baselines" / "image-driven"
sys.path.insert(0, str(IMAGE_DRIVEN))

from data import DTSDataset  # noqa: E402


def circ_mean(v):
  return np.arctan2(np.sin(v).mean(), np.cos(v).mean())


def circ_stats(diff):
  r = np.mean(np.exp(1j * diff))
  return np.angle(r), np.abs(r)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--idx", default=0, type=int)
  ap.add_argument("--city", default="new_york", type=str)
  ap.add_argument("--split", default="test", type=str)
  args = ap.parse_args()

  ds = DTSDataset(args.split, city=args.city)
  z, x, y = ds.df["tile"][args.idx]
  geo_path = f"{ds.data_dir}labels/{args.city}/road/{z}/{x}/{y}.geojson"
  mask_path = ds.df["label_mask"][args.idx]
  print(f"tile = ({z},{x},{y})")

  # Reproject to web-mercator (x = easting = East, y = northing = North), the
  # frame the paper computes orientation in.
  gdf = gpd.read_file(geo_path).to_crs(3857)
  print(f"geojson CRS -> EPSG:3857, n_segments: {len(gdf)}")

  mask = sparse.load_npz(mask_path).todense()
  l_road, l_road_id, _, l_samp_id, l_angle, l_angle_bin = [
      a.squeeze() for a in np.array_split(mask, 6, axis=2)
  ]
  samp = l_samp_id > 0  # l_angle is only defined at sampled pixels

  label, bgeo, bimg = [], [], []
  for k in np.unique(l_road_id):
    if k <= 0 or (k - 1) >= len(gdf):
      continue
    px = samp & (l_road_id == k)
    if px.sum() == 0:
      px = (l_road_id == k) & (l_angle != 0)
    if px.sum() == 0:
      continue
    la = circ_mean(l_angle[px])                       # segment's label heading
    cs = np.asarray(gdf.geometry.iloc[int(k) - 1].coords)
    dx, dy = cs[-1, 0] - cs[0, 0], cs[-1, 1] - cs[0, 1]  # start -> end, easting/northing
    if dx == 0 and dy == 0:
      continue
    label.append(la)
    bgeo.append(np.arctan2(dy, dx))                   # geographic: 0=East, +90=North, CCW
    bimg.append(np.arctan2(-dy, dx))                  # image frame (y down)

  label, bgeo, bimg = map(np.asarray, (label, bgeo, bimg))
  print(f"\nmatched {len(label)} segments. Sample (label | bearing_geo | bearing_img):")
  for i in range(min(12, len(label))):
    print(f"  {label[i]:+.3f}   {bgeo[i]:+.3f}   {bimg[i]:+.3f}")

  print("\nWhich convention matches l_angle (|R| near 1 = match):")
  for name, b in [("bearing_geo", bgeo), ("bearing_img", bimg),
                  ("-bearing_geo", -bgeo), ("-bearing_img", -bimg)]:
    off, consist = circ_stats(label - b)
    print(f"  l_angle vs {name:14s}: offset = {off:+.3f} rad "
          f"({np.degrees(off):+6.1f} deg)   consistency |R| = {consist:.3f}")
  print("\n=> row with |R|~1 is the convention; 'offset' = zero-point shift. "
        "Expect bearing_geo to match (|R|~1, offset~0) per the CVPR-2020 definition.")


if __name__ == "__main__":
  main()

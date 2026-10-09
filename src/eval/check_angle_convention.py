# Copyright © 2026.
"""Determine the angle convention of the mask's l_angle by comparing it, per
directed road segment, to the segment's geometric bearing from the geojson
(start -> end node). Prints which frame/sign matches and the zero-point offset,
so N/S/W/E can be labeled correctly. Usage: python src/eval/check_angle_convention.py --idx 0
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


def circ_stats(diff):
  """Mean offset and consistency |R| (1 = perfect) of a set of angle differences."""
  r = np.mean(np.exp(1j * diff))
  return np.angle(r), np.abs(r)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--idx", default=0, type=int)
  ap.add_argument("--city", default="new_york", type=str)
  ap.add_argument("--split", default="test", type=str)
  ap.add_argument("--max_segments", default=400, type=int)
  args = ap.parse_args()

  ds = DTSDataset(args.split, city=args.city)
  z, x, y = ds.df["tile"][args.idx]
  geo_path = f"{ds.data_dir}labels/{args.city}/road/{z}/{x}/{y}.geojson"
  mask_path = ds.df["label_mask"][args.idx]
  print(f"tile = ({z},{x},{y})")
  print(f"geojson = {geo_path}")

  gdf = gpd.read_file(geo_path)
  print(f"geojson columns: {list(gdf.columns)}")
  print(f"geojson CRS: {gdf.crs}   n_segments: {len(gdf)}")
  print(f"sample geometry[0] coords: {list(gdf.geometry.iloc[0].coords)[:3]} ...")

  mask = sparse.load_npz(mask_path).todense()
  l_road, l_road_id, _, l_samp_id, l_angle, l_angle_bin = [
      a.squeeze() for a in np.array_split(mask, 6, axis=2)
  ]
  print(f"\nl_angle range: {l_angle[l_road_id > 0].min():+.3f} .. "
        f"{l_angle[l_road_id > 0].max():+.3f} (radians)")

  label, bgeo, bimg = [], [], []
  for k in np.unique(l_road_id):
    if k <= 0 or (k - 1) >= len(gdf):
      continue
    px = l_road_id == k
    if px.sum() == 0:
      continue
    la = np.median(l_angle[px])                       # label angle for this segment
    cs = np.asarray(gdf.geometry.iloc[int(k) - 1].coords)
    dx, dy = cs[-1, 0] - cs[0, 0], cs[-1, 1] - cs[0, 1]  # start -> end displacement
    if dx == 0 and dy == 0:
      continue
    label.append(la)
    bgeo.append(np.arctan2(dy, dx))                   # geographic frame (y up)
    bimg.append(np.arctan2(-dy, dx))                  # image frame (y down)
    if len(label) >= args.max_segments:
      break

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
  print("\n=> the row with |R| closest to 1.0 is the convention; 'offset' is the "
        "zero-point shift. |R| near 1 for a +bearing => same rotation sign; for a "
        "-bearing => flipped sign. A low |R| everywhere => geometry not start->end "
        "ordered (180-deg ambiguity) -- tell me and we adjust.")


if __name__ == "__main__":
  main()

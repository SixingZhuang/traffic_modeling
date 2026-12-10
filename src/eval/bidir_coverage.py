# Copyright © 2026.
"""How much of the data has ground truth for BOTH directions of two-way roads?
Labels only (no model, CPU).

Twin pair (= the two directions of one two-way road), EXACT definition from OSM:
  segment a = (u -> v) and segment b = (v -> u) both exist in the tile's geojson
  (osmstartnode / osmendnode). The geojson lists every drawn segment, with or without
  speed data, so a missing partner means the road really has one direction in the data.

Answers:
  Q1  how many twin pairs are there?
  Q2  how many twin pairs have GT speed on BOTH sides at the labelled time?
      test / val : each list line = one image with ONE fixed (dow, hour).
                   (pairs with both sides observed at that (dow, hour))
      train      : no fixed time; every epoch each tile draws ONE slot uniformly from
                   its observed slots (utils.sample_time). Reported as the expected
                   number per epoch, and pairs with >=1 common observed slot.

Checks printed at the end (so the definition can be trusted):
  - geojson segment ids vs. segment ids drawn in the label mask
  - agreement with the OSM `osmoneway` tag
  - agreement with the old geometric twin detector (used by twin_metrics.py)

Usage (from baselines/image-driven; CPU is enough):
  PYTHONPATH="$PWD" python ../../src/eval/bidir_coverage.py --split test
  PYTHONPATH="$PWD" python ../../src/eval/bidir_coverage.py --split train
"""

import os
import sys
import glob
import json
import argparse
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visualize_twins import load_geom, seg_table, find_twins  # noqa: E402
from data import DTSDataset  # noqa: E402


def geojson_path(ds, idx, city):
  """labels/<city>/speed/z/x/y.csv -> labels/<city>/*/z/x/y.geojson"""
  z, x, y = Path(ds.df["label_speed"][idx]).with_suffix("").parts[-3:]
  hits = glob.glob(os.path.join(ds.data_dir, "labels", city, "*", z, x, y + ".geojson"))
  if len(hits) != 1:
    raise FileNotFoundError(f"expected 1 geojson for {z}/{x}/{y}, found {hits}")
  return hits[0]


def node_twins(features):
  """[(a, b)] with a < b, a = (u->v), b = (v->u). Also returns id -> oneway tag."""
  by_edge = defaultdict(list)
  oneway = {}
  for f in features:
    p = f["properties"]
    by_edge[(p["osmstartnode"], p["osmendnode"])].append(int(p["id"]))
    oneway[int(p["id"])] = p.get("osmoneway")
  pairs = set()
  for (u, v), ids in by_edge.items():
    for a in ids:
      for b in by_edge.get((v, u), []):
        if a != b:
          pairs.add((min(a, b), max(a, b)))
  return sorted(pairs), oneway


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--split", default="train")
  ap.add_argument("--city", default="new_york")
  ap.add_argument("--limit", default=None, type=int)  # first N rows only (smoke test)
  args = ap.parse_args()

  ds = DTSDataset(args.split, full=True, city=args.city)
  fixed_time = args.split != "train"
  rows = ds.df.index.to_numpy()
  if not fixed_time:   # train: one entry per tile
    rows = ds.df.drop_duplicates(subset="label_mask").index.to_numpy()
  if args.limit:
    rows = rows[:args.limit]

  t = Counter()
  exp_both = 0.0
  tag_twin, tag_single = Counter(), Counter()   # osmoneway tag of twin / non-twin segs
  cache_key, cache = None, None
  for k, idx in enumerate(rows):
    key = ds.df["label_mask"][idx]
    if key != cache_key:
      feats = json.load(open(geojson_path(ds, idx, args.city)))["features"]
      twins, oneway = node_twins(feats)
      road_id, abin = load_geom(ds, idx)
      mask_ids = set(np.unique(road_id).tolist()) - {0}
      geo_twins = set(find_twins(seg_table(road_id, abin)))
      sp = pd.read_csv(ds.df["label_speed"][idx])
      slots = {int(i): set(zip(g["dow"], g["hour"])) for i, g in sp.groupby("id")}
      all_slots = set(zip(sp["dow"], sp["hour"]))
      cache_key, cache = key, (twins, oneway, mask_ids, geo_twins, slots, all_slots)
    twins, oneway, mask_ids, geo_twins, slots, all_slots = cache

    in_twin = {s for p in twins for s in p}
    t["rows"] += 1
    t["segs"] += len(oneway)
    t["twin_segs"] += len(in_twin)
    t["pairs"] += len(twins)
    t["rows_with_pair"] += bool(twins)
    # checks
    t["geo_ids_not_in_mask"] += len(set(oneway) - mask_ids)
    t["mask_ids_not_in_geo"] += len(mask_ids - set(oneway))
    t["geo_pairs"] += len(geo_twins)
    t["geo_pairs_also_node"] += len(geo_twins & set(twins))
    for i, tag in oneway.items():
      (tag_twin if i in in_twin else tag_single)[str(tag)] += 1

    if fixed_time:
      now = (int(ds.df["dow"][idx]), int(ds.df["hour"][idx]))
      nb = 0
      for a, b in twins:
        on = (now in slots.get(a, ())) + (now in slots.get(b, ()))
        t[["none", "one", "both"][on]] += 1
        nb += on == 2
      t["rows_with_both"] += nb > 0
    else:
      n = len(all_slots)
      for a, b in twins:
        c = slots.get(a, set()) & slots.get(b, set())
        t["ever_both_same_slot"] += bool(c)
        exp_both += len(c) / n if n else 0.0
    print(f"[{k + 1}/{len(rows)}]", end="\r")

  p = lambda a, b: f"{a / b:.1%}" if b else "n/a"
  unit = "images (list lines)" if fixed_time else "tiles"
  print("\033[K", end="")
  print(f"=== {args.split}/{args.city}: {t['rows']} {unit} ===")
  print("\n-- Q1: how many twins (u->v and v->u both in the geojson) --")
  print(f"segments: {t['segs']} | in a twin pair: {t['twin_segs']} ({p(t['twin_segs'], t['segs'])})")
  print(f"twin pairs: {t['pairs']} | {unit} with >=1 twin pair: {t['rows_with_pair']} "
        f"({p(t['rows_with_pair'], t['rows'])})")
  print("\n-- Q2: twins with GT on BOTH sides at the labelled time --")
  if fixed_time:
    print(f"both sides: {t['both']} ({p(t['both'], t['pairs'])}) | one side: {t['one']} "
          f"({p(t['one'], t['pairs'])}) | neither: {t['none']} ({p(t['none'], t['pairs'])})")
    print(f"{unit} with >=1 both-sides pair: {t['rows_with_both']} ({p(t['rows_with_both'], t['rows'])})")
  else:
    print(f"expected both-sides pairs per epoch (each tile draws 1 slot): {exp_both:.1f} "
          f"({p(exp_both, t['pairs'])} of all twin pairs)")
    print(f"pairs with both sides observed in >=1 common slot (ever): {t['ever_both_same_slot']} "
          f"({p(t['ever_both_same_slot'], t['pairs'])})")
  print("\n-- checks --")
  print(f"geojson ids not drawn in mask: {t['geo_ids_not_in_mask']} | "
        f"mask ids missing from geojson: {t['mask_ids_not_in_geo']}")
  print(f"osmoneway tag of twin segments:     {dict(tag_twin)}")
  print(f"osmoneway tag of non-twin segments: {dict(tag_single)}")
  print(f"old geometric detector: {t['geo_pairs']} pairs, of which also node twins: "
        f"{t['geo_pairs_also_node']} ({p(t['geo_pairs_also_node'], t['geo_pairs'])}); "
        f"node twins found by it: {p(t['geo_pairs_also_node'], t['pairs'])}")


if __name__ == "__main__":
  main()

# Copyright © 2026.
"""How much of the data has ground truth for BOTH directions of two-way roads?
Labels only (no model, CPU).

A two-way road = a twin pair: two directed segments with opposite headings, parallel
strips < 30 px apart, similar size (same detector as visualize_twins.py / twin_metrics.py).
For every tile we read its full speed table (all (dow, hour) slots) and report:

  structure   segments, how many belong to a twin pair (= share of two-way road segments)
  ever        twin pairs with speed data on A / on B / on both, in ANY slot
  same slot   twin pairs with >=1 slot where BOTH sides are observed (needed to see the
              difference directly), and how many (pair, slot) such observations exist
  per draw    training draws one slot per tile uniformly from the tile's observed slots
              (utils.sample_time). Expected per draw: supervised segments, how many of them
              are twin sides whose partner is ALSO supervised in that draw, and the share
              of draws that contain at least one such pair.

Usage (from baselines/image-driven; CPU is enough):
  PYTHONPATH="$PWD" python ../../src/eval/bidir_coverage.py --split train
  PYTHONPATH="$PWD" python ../../src/eval/bidir_coverage.py --split test
"""

import sys
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visualize_twins import load_geom, seg_table, find_twins  # noqa: E402
from data import DTSDataset  # noqa: E402


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--split", default="train")
  ap.add_argument("--city", default="new_york")
  ap.add_argument("--limit", default=None, type=int)  # first N tiles only (smoke test)
  args = ap.parse_args()

  ds = DTSDataset(args.split, city=args.city)
  # one entry per tile (val/test lists may repeat a tile with different times)
  first = ds.df.drop_duplicates(subset="label_mask").index.to_numpy()
  if args.limit:
    first = first[:args.limit]

  t = dict(tiles=0, segs=0, twin_segs=0, pairs=0, ever_a_or_b=0, ever_both=0,
           same_slot_pairs=0, pair_slot_obs=0, one_side_pair_slot_obs=0,
           draws=0, sup_segs=0, sup_paired_segs=0, draws_with_pair=0)
  for k, idx in enumerate(first):
    road_id, abin = load_geom(ds, idx)
    seg = seg_table(road_id, abin)
    twins = find_twins(seg)
    sp = pd.read_csv(ds.df["label_speed"][idx])
    slots = {i: set(zip(g["dow"], g["hour"])) for i, g in sp.groupby("id")}
    all_slots = set(zip(sp["dow"], sp["hour"]))
    n = len(all_slots)

    t["tiles"] += 1
    t["segs"] += len(seg)
    t["twin_segs"] += len({s for p in twins for s in p})
    t["pairs"] += len(twins)
    common_any = set()
    paired_obs = 0                     # Σ over pairs of |common slots| (each = 2 segments)
    for a, b in twins:
      sa, sb = slots.get(a, set()), slots.get(b, set())
      c = sa & sb
      t["ever_a_or_b"] += bool(sa or sb)
      t["ever_both"] += bool(sa and sb)
      t["same_slot_pairs"] += bool(c)
      t["pair_slot_obs"] += len(c)
      t["one_side_pair_slot_obs"] += len(sa ^ sb)
      common_any |= c
      paired_obs += len(c)
    if n:
      t["draws"] += 1
      t["sup_segs"] += sum(len(slots.get(i, ())) for i in seg) / n   # expected per draw
      t["sup_paired_segs"] += 2 * paired_obs / n
      t["draws_with_pair"] += len(common_any) / n
    print(f"[{k + 1}/{len(first)}]", end="\r")

  p = lambda a, b: f"{a / b:.1%}" if b else "n/a"
  print("\033[K", end="")
  print(f"=== {args.split}/{args.city}: {t['tiles']} tiles ===")
  print(f"segments: {t['segs']} | in a twin pair (two-way road): {t['twin_segs']} "
        f"({p(t['twin_segs'], t['segs'])}) | twin pairs: {t['pairs']}")
  print("\n-- any time slot --")
  print(f"pairs with speed on at least one side: {t['ever_a_or_b']} ({p(t['ever_a_or_b'], t['pairs'])})")
  print(f"pairs with speed on both sides (maybe different slots): {t['ever_both']} "
        f"({p(t['ever_both'], t['pairs'])})")
  print(f"pairs with both sides in the SAME slot at least once: {t['same_slot_pairs']} "
        f"({p(t['same_slot_pairs'], t['pairs'])})")
  print(f"(pair, slot) with both sides observed: {t['pair_slot_obs']} | "
        f"with only one side observed: {t['one_side_pair_slot_obs']}")
  print("\n-- per training draw (one random observed slot per tile) --")
  if t["draws"]:
    print(f"supervised segments per draw:                 {t['sup_segs'] / t['draws']:.2f}")
    print(f"  of which twin sides with partner also seen:  {t['sup_paired_segs'] / t['draws']:.2f} "
          f"({p(t['sup_paired_segs'], t['sup_segs'])})")
    print(f"draws containing >=1 both-sides-observed pair: {t['draws_with_pair'] / t['draws']:.1%}")


if __name__ == "__main__":
  main()

# Copyright © 2026.
"""Investigation A: is the DTS speed/direction supervision lane-/direction-aware?

For one tile, report:
  (1) #road segments (ids) and #OSM ways,
  (2) opposing directed edges (same osmwayid with start/end nodes swapped) —
      i.e. whether the two travel directions are SEPARATE segment ids,
  (3) for each opposing pair: directed-angle difference, pixel counts, and the
      pixel-centroid distance (≈0 → same centreline/undivided; >0 → divided
      carriageways at distinct pixels),
  (4) the directed angle-bin histogram (does the GT actually span >180°?).

Run from baselines/image-driven:
    python eval/diag_direction.py [idx] [split] [city]
"""
import sys
import numpy as np
import geopandas as gpd

sys.path.insert(0, ".")
from data import DTSDataset  # noqa: E402

IDX = int(sys.argv[1]) if len(sys.argv) > 1 else 0
SPLIT = sys.argv[2] if len(sys.argv) > 2 else "test"
CITY = sys.argv[3] if len(sys.argv) > 3 else "new_york"

ds = DTSDataset(SPLIT, full=True, city=CITY)   # full=True → keep ALL road ids
_, targets = ds[IDX]
# targets = [road, speed, angle, angle_bin, count, samp_id, road_id]
angle = targets[2].numpy().squeeze()      # directed, radians
abin = targets[3].numpy().squeeze()       # 0..15 over [-pi,pi] (360°), -1 invalid
road_id = targets[6].numpy().squeeze()    # per-pixel segment id (all road)

ids = np.unique(road_id)
ids = ids[ids > 0].astype(int)
tile = ds.df["tile"][IDX]
print(f"tile {tile}  split={SPLIT}  city={CITY}")
print(f"#road segments (ids): {len(ids)}   image {road_id.shape}")


def seg_dir(i):
    m = road_id == i
    a = angle[m]
    a = a[a != 0]
    if len(a) == 0:
        return m.sum(), np.nan, (np.nan, np.nan)
    d = np.degrees(np.arctan2(np.mean(np.sin(a)), np.mean(np.cos(a))))
    ys, xs = np.nonzero(m)
    return int(m.sum()), round(float(d), 1), (ys.mean(), xs.mean())


info = {i: seg_dir(i) for i in ids}

print("\n=== directed angle-bin histogram (16 bins over 360°) ===")
v, c = np.unique(abin[abin >= 0], return_counts=True)
span = (v.max() - v.min()) if len(v) else 0
for vi, ci in zip(v, c):
    print(f"  bin {vi:2d}: {ci:7d}  {'#' * int(40 * ci / c.max())}")
print(f"bins present: {len(v)}/16  (span {span} bins ≈ {span*22.5:.0f}°; "
      f">8 bins ⇒ genuinely directed, not just axis)")

# map segment id -> geojson row (extract_speeds.py convention: row = id - 1)
z, x, y = tile
gj_path = f"{ds.data_dir}labels/{CITY}/road/{z}/{x}/{y}.geojson"
try:
    gj = gpd.read_file(gj_path)
except Exception as e:
    print(f"\n[!] cannot read geojson ({type(e).__name__}): {gj_path}")
    print("    -> send me `ls {}labels/{}/` so I can fix the path".format(ds.data_dir, CITY))
    sys.exit(0)
meta = gj.iloc[ids - 1][["osmwayid", "osmstartnode", "osmendnode"]].reset_index(drop=True)
meta["id"] = ids

print("\n=== opposing directed edges (same osmwayid, start/end swapped) ===")
pairs = 0
for w, g in meta.groupby("osmwayid"):
    if len(g) < 2:
        continue
    for a_ in range(len(g)):
        for b_ in range(a_ + 1, len(g)):
            ra, rb = g.iloc[a_], g.iloc[b_]
            if (ra.osmstartnode == rb.osmendnode and
                    ra.osmendnode == rb.osmstartnode):
                na, da, ca = info[ra.id]
                nb, db, cb = info[rb.id]
                adiff = abs((da - db + 180) % 360 - 180) if not (np.isnan(da) or np.isnan(db)) else np.nan
                cdist = (np.hypot(ca[0] - cb[0], ca[1] - cb[1])
                         if not any(np.isnan(v) for v in (*ca, *cb)) else np.nan)
                print(f"  way {w}: id{ra.id}(dir {da}°,{na}px) <-> id{rb.id}(dir {db}°,{nb}px)"
                      f" | Δangle={adiff:.0f}°  centroid_dist={cdist:.1f}px")
                pairs += 1
print(f"opposing directed pairs: {pairs}   (ways with >1 directed edge counted above)")
print(f"=> {'DIRECTIONS ARE separate ids' if pairs else 'NO opposing pairs: each road is a single directed id (likely one-way grid)'}")

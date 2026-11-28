# Copyright © 2026.
"""Investigation A (v2): does DTS supervision separate the two travel directions,
and how different are the two directions' speeds?

Per tile:
  * directions are read from angle_bin (l_angle is zeroed by data.py for segments
    with no speed sample at the sampled time, which made v1 print `nan`).
  * TWINS are found from the mask alone (no geojson id mapping needed):
    two segments whose directions differ by >=160 deg, with similar pixel counts
    (ratio 0.6-1.67) and pixel centroids < 30 px apart  ->  the two directions of
    one road, drawn as parallel strips.
  * for each twin: compare speed_mph_mean over every (dow, hour) where BOTH have
    observations -> mean |delta speed| (km/h) and correlation.
  * speed coverage: how many segments have any speed rows, mean #time slots/168.
  * (optional, needs geopandas) id->geojson mapping check: does each segment's
    geometry bearing (start->end) agree with its mask direction? Also lists the
    node-swapped geojson pairs with their mask-based delta angle.

Usage (from baselines/image-driven):
    python eval/diag_direction.py 0 1 2 3 4            # tile indices
    python eval/diag_direction.py 0 1 2 split=test city=new_york
"""
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from data import DTSDataset  # noqa: E402

try:
    import geopandas as gpd
except ImportError:
    gpd = None

ARGS = sys.argv[1:]
IDXS = [int(a) for a in ARGS if a.isdigit()] or [0]
SPLIT = next((a.split("=", 1)[1] for a in ARGS if a.startswith("split=")), "test")
CITY = next((a.split("=", 1)[1] for a in ARGS if a.startswith("city=")), "new_york")

MPH2KMH = 1.609344
BIN_C = -np.pi + (2 * np.arange(16) + 1) * (np.pi / 16)   # bin centres, rad


def circ_deg(rads):
    return float(np.degrees(np.arctan2(np.mean(np.sin(rads)), np.mean(np.cos(rads)))))


def adiff(a, b):
    return abs((a - b + 180) % 360 - 180)


def geom_bearing(g):
    """start->end bearing, deg, 0=East, CCW (handles lon/lat or projected)."""
    if g is None or g.is_empty:
        return np.nan
    if g.geom_type == "MultiLineString":
        g = max(g.geoms, key=lambda s: s.length)
    c = list(g.coords)
    (x0, y0), (x1, y1) = c[0][:2], c[-1][:2]
    lonlat = abs(y0) <= 90 and abs(x0) <= 180
    dx = (x1 - x0) * (np.cos(np.radians((y0 + y1) / 2)) if lonlat else 1.0)
    return float(np.degrees(np.arctan2(y1 - y0, dx)))


ds = DTSDataset(SPLIT, full=True, city=CITY)
print(f"split={SPLIT} city={CITY} tiles={IDXS}")

all_diff, all_corr, n_twins, n_segs = [], [], 0, 0
geo_votes = {"same": 0, "flip_y": 0, "rev": 0, "n": 0}

for IDX in IDXS:
    _, t = ds[IDX]
    abin = t[3].numpy().squeeze()
    road_id = t[6].numpy().squeeze().astype(int)
    tile = ds.df["tile"][IDX]
    ids = np.unique(road_id)
    ids = ids[ids > 0]
    n_segs += len(ids)

    seg = {}
    for i in ids:
        m = road_id == i
        b = abin[m]
        b = b[b >= 0]
        ys, xs = np.nonzero(m)
        seg[i] = dict(npix=int(m.sum()), dir=circ_deg(BIN_C[b]) if len(b) else np.nan,
                      cy=ys.mean(), cx=xs.mean())

    sp = pd.read_csv(ds.df["label_speed"][IDX])
    with_speed = set(sp["id"].unique()) & set(ids.tolist())
    slots = sp[sp["id"].isin(ids)].groupby("id").size()

    print(f"\n================ tile {tile} (idx {IDX}) ================")
    print(f"segments: {len(ids)} | with any speed obs: {len(with_speed)} "
          f"| mean time slots per segment: {slots.mean():.1f}/168")

    # ---- twins from the mask alone ----
    L = list(ids)
    twins = []
    for a in range(len(L)):
        for b in range(a + 1, len(L)):
            A, B = seg[L[a]], seg[L[b]]
            if np.isnan(A["dir"]) or np.isnan(B["dir"]):
                continue
            if adiff(A["dir"], B["dir"]) < 160:
                continue
            cd = float(np.hypot(A["cy"] - B["cy"], A["cx"] - B["cx"]))
            r = A["npix"] / max(B["npix"], 1)
            if cd < 30 and 0.6 < r < 1.67:
                twins.append((L[a], L[b], cd))
    n_twins += len(twins)

    print(f"twins (opposite dir, parallel, <30px): {len(twins)}")
    for a, b, cd in twins:
        A, B = seg[a], seg[b]
        sa = sp[sp["id"] == a][["dow", "hour", "speed_mph_mean"]]
        sb = sp[sp["id"] == b][["dow", "hour", "speed_mph_mean"]]
        mg = sa.merge(sb, on=["dow", "hour"], suffixes=("_a", "_b"))
        head = (f"  id{a}({A['dir']:.0f}°,{A['npix']}px) <-> id{b}({B['dir']:.0f}°,{B['npix']}px)"
                f"  dist={cd:.1f}px")
        if len(mg) == 0:
            print(head + "  | no common time slots")
            continue
        va = mg["speed_mph_mean_a"].to_numpy() * MPH2KMH
        vb = mg["speed_mph_mean_b"].to_numpy() * MPH2KMH
        d = np.abs(va - vb)
        all_diff += d.tolist()
        corr = float(np.corrcoef(va, vb)[0, 1]) if len(mg) > 2 and va.std() > 0 and vb.std() > 0 else np.nan
        if not np.isnan(corr):
            all_corr.append(corr)
        print(head + f"  | common slots={len(mg)}  mean {va.mean():.1f} vs {vb.mean():.1f} km/h"
                     f"  mean|Δ|={d.mean():.1f}  max|Δ|={d.max():.1f}  corr={corr:.2f}")

    # ---- optional: geojson mapping check ----
    if gpd is None:
        continue
    z, x, y = tile
    path = f"{ds.data_dir}labels/{CITY}/road/{z}/{x}/{y}.geojson"
    try:
        gj = gpd.read_file(path)
    except Exception as e:
        print(f"  [geojson skipped: {type(e).__name__}]")
        continue
    for i in ids:
        if i - 1 >= len(gj) or np.isnan(seg[i]["dir"]):
            continue
        gb = geom_bearing(gj.geometry.iloc[i - 1])
        if np.isnan(gb):
            continue
        geo_votes["n"] += 1
        geo_votes["same"] += adiff(gb, seg[i]["dir"]) < 30
        geo_votes["flip_y"] += adiff(-gb, seg[i]["dir"]) < 30
        geo_votes["rev"] += adiff(gb + 180, seg[i]["dir"]) < 30
    meta = gj.iloc[[i - 1 for i in ids if i - 1 < len(gj)]][
        ["osmwayid", "osmstartnode", "osmendnode"]].reset_index(drop=True)
    meta["id"] = [i for i in ids if i - 1 < len(gj)]
    swapped = []
    for w, g in meta.groupby("osmwayid"):
        for a in range(len(g)):
            for b in range(a + 1, len(g)):
                ra, rb = g.iloc[a], g.iloc[b]
                if ra.osmstartnode == rb.osmendnode and ra.osmendnode == rb.osmstartnode:
                    da, db = seg[ra.id]["dir"], seg[rb.id]["dir"]
                    swapped.append(adiff(da, db) if not (np.isnan(da) or np.isnan(db)) else np.nan)
    sw = np.array(swapped, dtype=float)
    sw = sw[~np.isnan(sw)]
    if len(sw):
        print(f"  geojson node-swapped pairs: {len(swapped)} | mask Δangle: "
              f"~180°: {(sw >= 160).sum()}  ~0°: {(sw <= 20).sum()}  other: {((sw > 20) & (sw < 160)).sum()}")

# ---------------- summary ----------------
print("\n================ SUMMARY ================")
print(f"tiles: {len(IDXS)} | segments: {n_segs} | twins: {n_twins} "
      f"({2 * n_twins / max(n_segs, 1):.0%} of segments belong to a twin)")
if all_diff:
    d = np.array(all_diff)
    print(f"twin speed difference over {len(d)} (twin, time) pairs:")
    print(f"  mean |Δ| = {d.mean():.2f} km/h   median = {np.median(d):.2f}   "
          f"p90 = {np.percentile(d, 90):.2f}")
    print(f"  |Δ| > 5 km/h: {(d > 5).mean():.0%}    |Δ| > 10 km/h: {(d > 10).mean():.0%}")
    if all_corr:
        print(f"  mean corr between the two directions over time: {np.mean(all_corr):.2f}")
    print("  (reference: model test RMSE ≈ 9 km/h)")
if geo_votes["n"]:
    n = geo_votes["n"]
    print(f"id->geojson mapping check ({n} segments, bearing within 30°): "
          f"as-is {geo_votes['same'] / n:.0%} | y-flipped {geo_votes['flip_y'] / n:.0%} "
          f"| reversed {geo_votes['rev'] / n:.0%}")
    print("  (>~80% in one column => mapping row=id-1 is right and that is the angle convention;"
          " all low => mapping is wrong, ignore the node-swap pairs)")

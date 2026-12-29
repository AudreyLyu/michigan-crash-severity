"""Linkage consistency check: how far is each crash's published point from the road segment the linear-referencing
rule assigned it to, and is that segment the nearest one?

The assignment uses route + milepoint only, never coordinates. The published coordinates turn out to lie on the
network (median distance ~0 m), i.e. the publisher geocoded them from route/milepoint as well, so this checks
consistency with the publisher's geocoding rather than ground truth.
Output: outputs/tables/02_linkage_validity.csv (one row per statistic).
Usage: python analysis/linkage_validity.py
"""
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "outputs" / "tables"
t0 = time.time()

roads = gpd.read_file(ROOT / "data" / "raw" / "road_jurisdiction.gpkg", engine="pyogrio",
                      columns=["seg_id", "pr"]).to_crs(32617)
c = pd.read_pickle(TAB / "crash_level.pkl")
a = c[c.seg_id.notna()][["seg_id", "PR", "XCORD", "YCORD", "detroit"]].copy()
plausible = a.XCORD.between(-84.16, -82.41) & a.YCORD.between(41.72, 43.17)   # same box as build_tables.py
print(f"read in {time.time() - t0:.0f}s; assigned {len(a):,}, plausible coordinates {plausible.sum():,}", flush=True)
a = a[plausible]

pts = gpd.GeoSeries(gpd.points_from_xy(a.XCORD, a.YCORD), crs=4326).to_crs(32617).values
geom = roads.set_index("seg_id").geometry
seg_geom = geom.reindex(a.seg_id.astype(roads.seg_id.dtype)).values
if pd.isna(seg_geom).any():
    raise ValueError(f"{pd.isna(seg_geom).sum()} assigned seg_ids missing from the road layer")
d_assigned = shapely.distance(pts, seg_geom)

tree = shapely.STRtree(roads.geometry.values)
nearest_idx = tree.query_nearest(pts, return_distance=False, all_matches=False)[1]
nearest_seg = roads.seg_id.to_numpy()[nearest_idx]
nearest_pr = roads.pr.to_numpy()[nearest_idx]
d_nearest = shapely.distance(pts, roads.geometry.values[nearest_idx])
same_seg = nearest_seg == a.seg_id.to_numpy()
same_route = nearest_pr.astype(np.int64) == a.PR.to_numpy().astype(np.int64)   # PR is float in crashes, int in roads
tie = (d_assigned - d_nearest) <= 1.0                                       # shared endpoint / overlapping carriageway
print(f"distances done in {time.time() - t0:.0f}s", flush=True)

rows = []
for scope, m in [("Seven counties", np.ones(len(a), bool)), ("Detroit", a.detroit.eq(1).to_numpy())]:
    d = d_assigned[m]
    rows += [dict(scope=scope, stat="assigned crashes with plausible coordinates", value=int(m.sum())),
             dict(scope=scope, stat="median distance to assigned segment (m)", value=float(np.median(d))),
             dict(scope=scope, stat="p90 distance to assigned segment (m)", value=float(np.quantile(d, 0.9))),
             dict(scope=scope, stat="share within 15 m", value=float((d <= 15).mean())),
             dict(scope=scope, stat="share within 50 m", value=float((d <= 50).mean())),
             dict(scope=scope, stat="share within 100 m", value=float((d <= 100).mean())),
             dict(scope=scope, stat="share beyond 500 m", value=float((d > 500).mean())),
             dict(scope=scope, stat="share whose nearest segment is the assigned one", value=float(same_seg[m].mean())),
             dict(scope=scope, stat="share whose nearest segment is on the same route",
                  value=float(same_route[m].mean())),
             dict(scope=scope, stat="share whose assigned segment is within 1 m of the nearest distance (tie)",
                  value=float(tie[m].mean())),
             dict(scope=scope, stat="share whose assigned segment is at most 15 m farther than the nearest segment",
                  value=float(((d_assigned[m] - d_nearest[m]) <= 15).mean()))]
pd.DataFrame(rows).to_csv(TAB / "02_linkage_validity.csv", index=False, float_format="%.5g")
print(pd.DataFrame(rows).to_string())
print(f"total {time.time() - t0:.0f}s")

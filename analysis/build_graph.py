"""Road-network graph over the corridor frame .

Nodes: the corridor-frame segments (one screen line, non-freeway, lane volume > 0).
Edges: two segments are adjacent if an endpoint of one lies within 10 m of the other segment (shared or nearly
shared intersections and continuations), projected to UTM 17N. Undirected, no self-loops.

Output: outputs/tables/graph_corridor.npz  (seg_id, edge_src, edge_dst as node indices)
Usage: python analysis/build_graph.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parent))
import roadway as rw  # noqa: E402
from paths import RAW  # noqa: E402

TAB = Path(__file__).resolve().parents[1] / "outputs" / "tables"
TOL = 10.0


def main():
    f = pd.read_pickle(TAB / "segment_year.pkl")
    cor = rw.corridor_segments(f)
    ids = np.sort(cor.seg_id.unique())
    roads = gpd.read_file(RAW / "road_jurisdiction.gpkg", engine="pyogrio",
                          columns=["seg_id"]).to_crs(32617)
    roads = roads[roads.seg_id.isin(ids)].set_index("seg_id").loc[ids]
    geoms = roads.geometry.values
    pos = {s: k for k, s in enumerate(ids)}
    # endpoints of each (multi)line
    starts, ends = [], []
    for g in geoms:
        parts = list(g.geoms) if g.geom_type.startswith("Multi") else [g]
        starts.append(shapely.Point(parts[0].coords[0]))
        ends.append(shapely.Point(parts[-1].coords[-1]))
    tree = shapely.STRtree(geoms)
    src, dst = [], []
    for pts in (starts, ends):
        a, b = tree.query(np.array(pts, dtype=object), predicate="dwithin", distance=TOL)
        src.append(a); dst.append(b)
    src, dst = np.concatenate(src), np.concatenate(dst)
    keep = src != dst
    e = np.unique(np.sort(np.stack([src[keep], dst[keep]], 1), axis=1), axis=0)
    np.savez_compressed(TAB / "graph_corridor.npz", seg_id=ids, edge_src=e[:, 0], edge_dst=e[:, 1])
    deg = np.bincount(np.concatenate([e[:, 0], e[:, 1]]), minlength=len(ids))
    print(f"nodes {len(ids):,}, undirected edges {len(e):,}, mean degree {deg.mean():.2f}, isolated {int((deg == 0).sum()):,}")


if __name__ == "__main__":
    main()

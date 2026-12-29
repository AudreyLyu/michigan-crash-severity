"""Assign every crash to one segment of the 2022 road inventory.

A crash report names a route (PR) and a milepoint (MP); an inventory segment covers a milepoint interval of a route.
  1. Candidates are all segments of the same route whose interval contains the milepoint, end points included.
  2. A single candidate is accepted.
  3. Several candidates arise mostly where one segment ends and the next begins. They are separated, in this order, by
     the road link identifier in the report, by the distance from the reported location, and by the milepoint order
     (the segment that starts there).
Crashes without a usable route and milepoint, or outside every interval, stay unassigned and remain in the severity
analyses, which do not need a segment.

Output: data/work/crash_segment.csv.gz (CRASHID_UD10, seg_id, how)
"""
from __future__ import annotations

import sqlite3

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from paths import RAW, ROOT

WORK = ROOT / "data" / "work"
UTM = 32617          # metres, UTM zone 17N
SAME_PLACE = 1.0     # two distances within a metre count as equal


def read(layer: str, columns: list[str], order: str | None = None) -> pd.DataFrame:
    with sqlite3.connect(f"file:{(RAW / f'{layer}.gpkg').resolve()}?mode=ro&immutable=1", uri=True) as db:
        return pd.read_sql_query(f"SELECT {', '.join(columns)} FROM {layer}" + (f" ORDER BY {order}" if order else ""), db)


def containing(points: pd.DataFrame, intervals: pd.DataFrame) -> pd.DataFrame:
    """All (point, interval) pairs with the same route and low <= at <= high.

    points: columns route, at. intervals: columns route, low, high. Returns positions into both tables.
    Intervals are sorted by route and start. For each point the search steps back from the last interval that starts at
    or before it, and stops when no earlier interval of the route reaches that far.
    """
    iv = intervals.reset_index(drop=True)
    iv = iv[iv.route.gt(0) & iv.low.notna() & iv.high.notna()].astype({"route": float}).sort_values(["route", "low", "high"], kind="stable")
    pt = points.reset_index(drop=True)
    pt = pt[pt.route.gt(0) & pt["at"].notna()].astype({"route": float})
    # one sortable key per (route, position): the rank of the route, plus the position scaled below one
    routes, scale = np.unique(iv.route), max(iv.high.max(), pt["at"].max()) * 2
    rank = np.searchsorted(routes, pt.route)
    known = (rank < len(routes)) & (routes[np.minimum(rank, len(routes) - 1)] == pt.route.to_numpy())
    pt, rank = pt[known], rank[known]
    iv_rank = np.searchsorted(routes, iv.route)
    lows = iv_rank * scale + iv.low.to_numpy()
    reach = pd.Series(iv.high.to_numpy()).groupby(iv_rank).cummax().to_numpy()   # furthest end so far on the route
    at = pt["at"].to_numpy()
    here = np.searchsorted(lows, rank * scale + at, side="right") - 1
    who, pairs = np.arange(len(pt)), []
    while len(who):
        ok = (here >= 0) & (iv_rank[np.maximum(here, 0)] == rank[who]) & (reach[np.maximum(here, 0)] >= at[who])
        who, here = who[ok], here[ok]
        inside = (iv.low.to_numpy()[here] <= at[who]) & (iv.high.to_numpy()[here] >= at[who])   # exact, without the key
        pairs.append(np.column_stack([pt.index.to_numpy()[who[inside]], iv.index.to_numpy()[here[inside]]]))
        here = here - 1
    return pd.DataFrame(np.concatenate(pairs), columns=["point", "interval"]).sort_values(["point", "interval"], ignore_index=True)


def assign() -> pd.DataFrame:
    crashes = read("crashes", ["CRASHID_UD10", "PR", "MP", "FALINKID", "XCORD", "YCORD"], "CRASHID_UD10")
    roads = gpd.read_file(RAW / "road_jurisdiction.gpkg", engine="pyogrio",
                          columns=["seg_id", "pr", "bmp", "emp", "falink_id"]).to_crs(UTM)
    pairs = containing(crashes.rename(columns={"PR": "route", "MP": "at"})[["route", "at"]],
                       roads.rename(columns={"pr": "route", "bmp": "low", "emp": "high"})[["route", "low", "high"]])
    size = pairs.groupby("point").interval.transform("size")
    single, several = pairs[size.eq(1)].assign(how="only candidate"), pairs[size.gt(1)].copy()

    link = crashes.FALINKID.to_numpy()[several.point]
    several["same_link"] = (link == roads.falink_id.to_numpy()[several.interval]) & (link > 0)
    plausible = crashes.XCORD.between(-84.16, -82.41) & crashes.YCORD.between(41.72, 43.17)
    where = gpd.GeoSeries(gpd.points_from_xy(crashes.XCORD[several.point], crashes.YCORD[several.point]), crs=4326).to_crs(UTM)
    gap = shapely.distance(where.values, roads.geometry.values[several.interval])
    several["gap"] = np.where(plausible.to_numpy()[several.point], np.round(gap / SAME_PLACE), 0)
    several["start"] = roads.bmp.to_numpy()[several.interval]
    several = several.sort_values(["point", "same_link", "gap", "start"], ascending=[True, False, True, False])
    best, second = several.groupby("point").nth(0).set_index("point"), several.groupby("point").nth(1).set_index("point")
    best["how"] = np.select([best.same_link & ~second.same_link, best.gap < second.gap],
                            ["link identifier", "location"], "milepoint order")
    chosen = pd.concat([single, best.reset_index()])[["point", "interval", "how"]].set_index("point")
    out = crashes[["CRASHID_UD10"]].join(pd.DataFrame({"seg_id": pd.Series(roads.seg_id.to_numpy()[chosen.interval], chosen.index),
                                                       "how": chosen.how}))
    usable = crashes.PR.gt(0) & crashes.MP.notna()
    out["how"] = out.how.fillna(pd.Series(np.where(usable, "outside every segment", "no route or milepoint"), out.index))
    return out


if __name__ == "__main__":
    WORK.mkdir(parents=True, exist_ok=True)
    table = assign()
    table.to_csv(WORK / "crash_segment.csv.gz", index=False)
    print(table.how.value_counts().to_string())
    print(f"assigned {table.seg_id.notna().sum():,} of {len(table):,} crashes ({table.seg_id.notna().mean():.1%})")

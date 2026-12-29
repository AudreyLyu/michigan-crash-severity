"""Match inventory segments to the lines of SEMCOG's excess-capacity screen.

The two layers share no identifier, so the match is spatial: a segment belongs to a screen line if at least 80% of its
length lies within 15 m of the line. A segment that matches several lines is left without a traffic volume.

Output: data/work/segment_capacity.csv.gz (seg_id, capacity_candidates, flag, lane_vol)
"""
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from paths import RAW, ROOT

UTM, BAND, SHARE = 32617, 15.0, 0.80


def match() -> pd.DataFrame:
    roads = gpd.read_file(RAW / "road_jurisdiction.gpkg", engine="pyogrio", columns=["seg_id"]).to_crs(UTM)
    lines = gpd.read_file(RAW / "excess.gpkg", engine="pyogrio", columns=["LANE_VOL", "ALL_FLAG_1"]).to_crs(UTM)
    r, k = shapely.STRtree(lines.geometry.values).query(roads.geometry.values, predicate="dwithin", distance=BAND)
    near = shapely.buffer(lines.geometry.values, BAND)
    inside = shapely.length(shapely.intersection(roads.geometry.values[r], near[k]))
    share = inside / np.maximum(shapely.length(roads.geometry.values[r]), 1e-9)
    hit = pd.DataFrame({"r": r, "k": k})[share >= SHARE]
    found = hit.groupby("r").k.agg(["size", "first"])
    out = pd.DataFrame({"seg_id": roads.seg_id, "capacity_candidates": found["size"].reindex(roads.index, fill_value=0)})
    one = found.index[found["size"].eq(1)]
    for name, source in (("flag", "ALL_FLAG_1"), ("lane_vol", "LANE_VOL")):
        out[name] = pd.Series(lines[source].to_numpy()[found.loc[one, "first"]], index=one).reindex(roads.index)
    return out


if __name__ == "__main__":
    (ROOT / "data" / "work").mkdir(parents=True, exist_ok=True)
    table = match()
    table.to_csv(ROOT / "data" / "work" / "segment_capacity.csv.gz", index=False)
    print(table.capacity_candidates.clip(upper=2).value_counts().rename({0: "no line", 1: "one line", 2: "several lines"}).to_string())

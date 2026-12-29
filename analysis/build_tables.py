"""Build the two tables behind every analysis: one row per crash, and one row per road segment and year.

Inputs: the four SEMCOG layers in data/raw, and the two matches made by link_roads.py and link_capacity.py.
Outputs: outputs/tables/crash_level.pkl, segment_year.pkl (large, not in the repository) and 01_accounting.csv.

Pavement ratings are taken from the year before the crash, so that a repair made afterwards cannot be mistaken for
the condition at the time. A crash finds its rating directly by route and milepoint. A segment gets the average of
the ratings that overlap it, weighted by length.

Usage: python analysis/build_tables.py
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from link_roads import WORK, containing, read
from paths import TAB as OUT

YEARS = range(2016, 2026)
DETROIT = 5      # municipality code in the road inventory
t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------
# Crash-level attributes
# ---------------------------------------------------------------------------------------------
TOD = {**{h: "0_Midday(10-14)" for h in range(10, 15)}, **{h: "1_AM(6-9)" for h in range(6, 10)},
       **{h: "2_PM(15-18)" for h in range(15, 19)}, **{h: "3_Evening(19-21)" for h in range(19, 22)},
       **{h: "4_Night(22-5)" for h in [22, 23, 0, 1, 2, 3, 4, 5]}}
LIGHT = {1: "day", 2: "dawn_dusk", 3: "dawn_dusk", 4: "dark_lit", 5: "dark_unlit"}
SURF = {1: "dry", 2: "wet", 3: "snow_ice", 4: "snow_ice", 6: "snow_ice"}
WX = {1: "clear", 2: "cloudy", 3: "fog", 4: "rain", 5: "snow", 7: "snow"}
CTYPE = {1: "single", 2: "headon", 3: "headon_lt", 4: "angle", 5: "rear", 6: "rear", 7: "rear",
         8: "sideswipe", 9: "sideswipe", 10: "code10", 97: "code97"}
FLAGS = ["PEDESTRIAN", "BICYCLE", "MOTORCYCLE", "ALCOHOL", "DRUG", "HITNRUN", "SPEEDING", "DISTRACTED",
         "INTR_INVL_IND", "DEER", "YOUNG", "ELDERLY", "UNBELTED", "WORK_ZONE"]


def solar_elevation(utc, lat, lon):
    n = utc.to_julian_date().to_numpy() - 2451545.0
    L = np.radians((280.46 + 0.9856474 * n) % 360)
    g = np.radians((357.528 + 0.9856003 * n) % 360)
    lam = L + np.radians(1.915) * np.sin(g) + np.radians(0.020) * np.sin(2 * g)
    eps = np.radians(23.439 - 0.0000004 * n)
    dec = np.arcsin(np.sin(eps) * np.sin(lam))
    ra = np.arctan2(np.cos(eps) * np.sin(lam), np.cos(lam))
    gmst = (18.697374558 + 24.06570982441908 * n) % 24
    ha = np.radians(gmst * 15 + lon) - ra
    la = np.radians(lat)
    return np.degrees(np.arcsin(np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha)))


def crash_table() -> pd.DataFrame:
    cols = ["CRASHID_UD10", "YEAR", "MONTH", "DAY", "WEEKDAY", "HOUR", "TIME_FULL", "DATE_FULL", "community",
            "cntname", "LIGHTING", "ROADCONDIT", "WEATHER", "CRSHTYPEO", "SPEEDLIMIT", "ROADLANES", "NFC",
            "XCORD", "YCORD", "PR", "MP", "HIGH_SEVER", "KCOUNT", "ACOUNT", *FLAGS]
    df = read("crashes", cols, "CRASHID_UD10")
    df["ka"] = df.HIGH_SEVER.isin([1, 2]).astype(int)
    if (df.ka != ((df.KCOUNT > 0) | (df.ACOUNT > 0)).astype(int)).any():
        raise ValueError("HIGH_SEVER disagrees with KCOUNT/ACOUNT")
    df["k"] = df.HIGH_SEVER.eq(1).astype(int)
    df["valid_hour"] = df.HOUR.between(0, 23)
    df["tod"] = df.HOUR.map(TOD)
    df["weekend"] = df.WEEKDAY.isin([1, 7]).astype(int)
    df["light"] = df.LIGHTING.map(LIGHT).fillna("unknown")
    df["surf"] = df.ROADCONDIT.map(SURF).fillna("other")
    df["wx"] = df.WEATHER.map(WX).fillna("other")
    df["ctype"] = df.CRSHTYPEO.map(CTYPE).fillna("unknown")
    df["spd"] = pd.cut(df.SPEEDLIMIT.where(df.SPEEDLIMIT > 0), [0, 25, 35, 45, 90],
                       labels=["le25", "30_35", "40_45", "ge50"]).astype(object).fillna("unknown")
    df["county"] = df.cntname.fillna("unknown")
    df["detroit"] = df.community.eq("Detroit").astype(int)
    date = pd.to_datetime(df.DATE_FULL, format="%m/%d/%Y", errors="coerce")
    rebuilt = pd.to_datetime(dict(year=df.YEAR, month=df.MONTH, day=df.DAY), errors="coerce")
    df["date"] = date.where(date.dt.year.eq(df.YEAR), rebuilt)
    df["day_id"] = pd.factorize(df.date)[0]
    df["month"] = df.date.dt.month
    tf = pd.to_numeric(df.TIME_FULL, errors="coerce")
    minute = np.where((tf // 100 == df.HOUR) & (tf % 100 < 60), tf % 100, 30)
    plausible = df.XCORD.between(-84.16, -82.41) & df.YCORD.between(41.72, 43.17)
    lat = np.where(plausible, df.YCORD, 42.33)
    lon = np.where(plausible, df.XCORD, -83.05)
    local = df.date + pd.to_timedelta(df.HOUR.where(df.valid_hour, 12), "h") + pd.to_timedelta(minute, "m")
    utc = pd.DatetimeIndex(local.dt.tz_localize("America/Detroit", ambiguous="NaT",
                                                nonexistent="shift_forward").dt.tz_convert("UTC"))
    df["sun_elev"] = np.where(df.valid_hour, solar_elevation(utc, lat, lon), np.nan)
    df["sun"] = pd.cut(df.sun_elev, [-91, -6, 0, 91], labels=["dark", "twilight", "light"]).astype(object)
    df["sun"] = df.sun.fillna("unknown")
    return df.drop(columns=["KCOUNT", "ACOUNT", "DATE_FULL", "TIME_FULL", "cntname", "community"])


# ---------------------------------------------------------------------------------------------
# Pavement
# ---------------------------------------------------------------------------------------------
def pavement_frame() -> pd.DataFrame:
    rating_cols = [f"AS_OF_{y % 100:02}" for y in range(2003, 2025)]
    pav = read("pavement", ["PR AS pr", "BMP AS bmp", "EMP AS emp", "LANES", *rating_cols])
    return pav[pav.emp > pav.bmp].reset_index(drop=True)      # a few records have no length


def rating_col(year: int) -> str | None:
    return f"AS_OF_{year % 100:02}" if 2003 <= year <= 2024 else None


def crash_pavement(crashes: pd.DataFrame, pav: pd.DataFrame) -> pd.DataFrame:
    """Prior-year and same-year rating at the milepoint of each crash.

    Rating intervals can overlap. If all intervals at the milepoint that hold a rating from 1 to 10 agree, that rating
    is used; if they disagree, the crash is left unrated.
    """
    pairs = containing(crashes.reset_index(drop=True).rename(columns={"PR": "route", "MP": "at"})[["route", "at"]],
                       pav.rename(columns={"pr": "route", "bmp": "low", "emp": "high"})[["route", "low", "high"]])
    year = crashes.YEAR.to_numpy()[pairs.point]
    ratings = pav[[f"AS_OF_{y % 100:02}" for y in range(2003, 2025)]].to_numpy(dtype=float)
    out = pd.DataFrame(index=range(len(crashes)))
    out["pav_candidates"] = pairs.groupby("point").size().reindex(out.index, fill_value=0)
    out["pav_lanes"] = pd.Series(pav.LANES.to_numpy(dtype=float)[pairs.interval]).groupby(pairs.point).median()
    for name, lag in (("pav_prev", 1), ("pav_same", 0)):
        column = year - lag - 2003
        value = np.where(column < ratings.shape[1], ratings[pairs.interval, np.minimum(column, ratings.shape[1] - 1)], np.nan)
        value = pd.Series(np.where((value >= 1) & (value <= 10), value, np.nan)).groupby(pairs.point).agg(["min", "max"])
        agreed = value["min"].where(value["min"].eq(value["max"]))
        out[name] = agreed
        if name == "pav_prev":
            conflict = (value["max"] > value["min"]).reindex(out.index, fill_value=False)
            out["pav_prev_status"] = np.select([out.pav_prev.notna(), conflict, out.pav_candidates.gt(0)],
                                               ["rated", "conflicting ratings", "unrated"], "no rating interval")
    return out.set_index(crashes.index)


def segment_pavement(roads: pd.DataFrame, pav: pd.DataFrame) -> pd.DataFrame:
    """Length-weighted prior-year rating per segment-year over clipped same-route overlaps."""
    pairs = roads[["seg_id", "pr", "bmp", "emp"]].merge(pav, on="pr", suffixes=("", "_p"))
    lo = np.maximum(pairs.bmp, pairs.bmp_p)
    hi = np.minimum(pairs.emp, pairs.emp_p)
    pairs = pairs.assign(overlap=(hi - lo)).query("overlap > 0")
    rows = []
    seg_len = roads.set_index("seg_id").eval("emp - bmp")
    for yr in YEARS:
        col = rating_col(yr - 1)
        r = pairs[col]
        ok = r.between(1, 10)
        g = pairs[ok].assign(w=pairs.overlap[ok], wr=pairs.overlap[ok] * r[ok]).groupby("seg_id")[["w", "wr"]].sum()
        rows.append(pd.DataFrame({"seg_id": g.index, "year": yr, "pav_prev_seg": (g.wr / g.w).to_numpy(),
                                  "pav_prev_cov": np.minimum(g.w / seg_len.reindex(g.index), 1).to_numpy()}))
    lanes = pairs.dropna(subset=["LANES"]).assign(wl=lambda x: x.overlap * x.LANES).groupby("seg_id")[["overlap", "wl"]].sum()
    return pd.concat(rows, ignore_index=True), (lanes.wl / lanes.overlap).rename("pav_lanes_seg")


def main():
    crashes = crash_table()
    log(f"crash table: {len(crashes):,} rows, {crashes.ka.sum():,} K/A")

    roads = read("road_jurisdiction", ["seg_id", "pr", "bmp", "emp", "legalsystem", "nfc", "trafalign", "ramp", "countyl",
                                       "road_name", "semmcdl", "semmcdr"])
    roads["miles"] = roads.emp - roads.bmp
    roads["either_detroit"] = (roads.semmcdl.eq(DETROIT) | roads.semmcdr.eq(DETROIT)).astype(int)
    roads = roads.drop(columns=["semmcdl", "semmcdr"])
    cap = pd.read_csv(WORK / "segment_capacity.csv.gz")
    roads = roads.merge(cap, on="seg_id", how="left", validate="one_to_one")

    link = pd.read_csv(WORK / "crash_segment.csv.gz")
    crashes = crashes.merge(link.rename(columns={"how": "assignment"}), on="CRASHID_UD10", how="left", validate="one_to_one")
    on_road = roads.set_index("seg_id")[["legalsystem", "nfc", "either_detroit", "capacity_candidates", "flag", "lane_vol"]]
    crashes = crashes.join(on_road.rename(columns={"legalsystem": "road_legalsystem", "nfc": "road_nfc",
                                                   "either_detroit": "seg_detroit"}), on="seg_id")
    log("joined road segments and the capacity screen")

    pav = pavement_frame()
    crashes = crashes.join(crash_pavement(crashes, pav))
    log("linked crashes to pavement (prior-year and same-year)")
    crashes.to_pickle(OUT / "crash_level.pkl")

    seg_pav, seg_lanes = segment_pavement(roads, pav)
    roads = roads.join(seg_lanes, on="seg_id")
    assigned = crashes[crashes.seg_id.notna()]
    counts = assigned.groupby(["seg_id", "YEAR"]).agg(crashes=("ka", "size"), ka=("ka", "sum"))
    frame = pd.MultiIndex.from_product([roads.seg_id, YEARS], names=["seg_id", "YEAR"]).to_frame(index=False)
    frame = frame.merge(counts.reset_index(), on=["seg_id", "YEAR"], how="left").fillna({"crashes": 0, "ka": 0})
    frame = frame.merge(roads, on="seg_id", how="left")
    frame = frame.merge(seg_pav.rename(columns={"year": "YEAR"}), on=["seg_id", "YEAR"], how="left")
    frame[["crashes", "ka"]] = frame[["crashes", "ka"]].astype(int)
    frame.to_pickle(OUT / "segment_year.pkl")
    log(f"segment-year frame: {len(frame):,} rows")

    # Accounting and coverage tables (every exclusion counted).
    acc = [dict(item="crash reports 2016-2025", n=len(crashes), ka=int(crashes.ka.sum())),
           dict(item="valid hour (severity population)", n=int(crashes.valid_hour.sum()),
                ka=int(crashes.ka[crashes.valid_hour].sum()))]
    for st, g in crashes.groupby("assignment"):
        acc.append(dict(item=f"road assignment: {st}", n=len(g), ka=int(g.ka.sum())))
    for st, g in crashes.groupby(crashes.capacity_candidates.fillna(-1).clip(upper=2)):
        label = {-1: "no accepted segment", 0: "segment not on the screen", 1: "segment on one screen line",
                 2: "segment on multiple screen lines"}[int(st)]
        acc.append(dict(item=f"road-diet screen: {label}", n=len(g), ka=int(g.ka.sum())))
    for st, g in crashes.groupby("pav_prev_status"):
        acc.append(dict(item=f"pavement prior-year: {st}", n=len(g), ka=int(g.ka.sum())))
    pd.DataFrame(acc).to_csv(OUT / "01_accounting.csv", index=False)
    if frame.crashes.sum() != len(assigned):
        raise ValueError("segment-year counts do not reconcile to assigned crashes")
    log(f"accounting written; segment-year crashes reconcile to {len(assigned):,} assigned crashes")


if __name__ == "__main__":
    main()

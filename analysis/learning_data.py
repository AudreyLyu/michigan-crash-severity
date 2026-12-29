"""Learning frames for the decision-fit ranking models.

Two strictly temporal windows over the corridor frame (all corridor segments are nodes; candidates are the
screened ones, where the decision is made):
  A (train / model selection):  history 2016-2018  ->  targets 2019-2020
  B (test):                      history 2018-2020  ->  targets 2021-2025   (same test years as the screen test)
Features use only the history years: road attributes, crash history by type, SPF and Empirical Bayes estimates
fitted on the history window, and graph-neighbour / corridor averages of the history rates.

Outputs: outputs/tables/learn_window_A.pkl, learn_window_B.pkl
Usage: python analysis/learning_data.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import roadway as rw  # noqa: E402
import screen_robustness as sr  # noqa: E402

TAB = Path(__file__).resolve().parents[1] / "outputs" / "tables"
WINDOWS = {"A": ([2016, 2017, 2018], [2019, 2020]), "B": ([2018, 2019, 2020], [2021, 2022, 2023, 2024, 2025]),
           # horizon-matched variants: 2-year history, longer targets
           "A2": ([2016, 2017], [2018, 2019, 2020]), "B2": ([2019, 2020], [2021, 2022, 2023, 2024, 2025])}


def crash_history(c, ids, years):
    h = c[c.seg_id.isin(ids) & c.YEAR.isin(years)]
    g = h.groupby("seg_id")
    out = pd.DataFrame({
        "h_crashes": g.size(), "h_ka": g.ka.sum(), "h_k": g.k.sum(),
        "h_ped": g.PEDESTRIAN.sum(), "h_bike": g.BICYCLE.sum(), "h_moto": g.MOTORCYCLE.sum(),
        "h_night": g.tod.apply(lambda s: s.astype(str).str.contains("Night").sum()),
        "h_single": g.ctype.apply(lambda s: (s == "single").sum()), "h_alcohol": g.ALCOHOL.sum(),
        "h_last_year": h[h.YEAR == max(years)].groupby("seg_id").size()})
    return out.reindex(ids).fillna(0.0)


def build(f, c, graph, hist, target):
    w = sr.window_frame(f, hist, target).set_index("seg_id")
    ids = graph["seg_id"]
    w = w.loc[ids]
    years = len(hist)
    X = pd.DataFrame(index=ids)
    X["log_miles"] = np.log(w.miles)
    X["log_lane_vol"] = np.log(w.lane_vol)
    X["lanes"] = w.pav_lanes_seg.fillna(w.pav_lanes_seg.median())
    X["flag"] = w.flag.fillna(0)
    X["candidate"] = w.flag.between(1, 5).astype(float)
    X["detroit"] = w.either_detroit.astype(float)
    X["directional"] = w.trafalign.isin(["+", "-"]).astype(float)
    X["pav"] = w.pav_prev_seg.fillna(-1)
    for col, vals in [("nfc", w.nfc), ("legal", w.legalsystem), ("county", rw.semcog_county(w.countyl))]:
        X = X.join(pd.get_dummies(vals.astype(str), prefix=col, dtype=float))
    hist_df = crash_history(c, ids, hist)
    per = years * w.miles
    for col in hist_df:
        X[col + "_rate"] = hist_df[col] / (w.miles * (1 if col == "h_last_year" else years))
    X["h_crashes"] = hist_df.h_crashes
    X["h_ka"] = hist_df.h_ka
    # SPF / EB fitted on the history window (all corridor segments)
    wr = w.reset_index()
    for outcome, tag in [("crashes_train", "all"), ("ka_train", "ka")]:
        mu, a = sr.spf(wr, outcome, years)
        wgt = 1 / (1 + a * mu)
        eb = wgt * mu + (1 - wgt) * wr[outcome].to_numpy()
        X[f"spf_{tag}_rate"] = mu / per.to_numpy()
        X[f"eb_{tag}_rate"] = eb / per.to_numpy()
    # graph-neighbour means and corridor (route x volume x category) means of history rates
    n = len(ids)
    src = np.concatenate([graph["edge_src"], graph["edge_dst"]])
    dst = np.concatenate([graph["edge_dst"], graph["edge_src"]])
    deg = np.bincount(dst, minlength=n).astype(float)
    for col in ["h_crashes_rate", "h_ka_rate", "eb_all_rate"]:
        v = X[col].to_numpy()
        X[f"nbr_{col}"] = np.where(deg > 0, np.bincount(dst, weights=v[src], minlength=n) / np.maximum(deg, 1), np.nan)
        key = w.pr.astype(str) + "_" + w.lane_vol.round(3).astype(str) + "_" + w.flag.fillna(0).astype(str)
        X[f"cor_{col}"] = X.groupby(key.to_numpy())[col].transform("mean")
    X["degree"] = deg
    X = X.fillna(-1.0)
    meta = pd.DataFrame({"seg_id": ids, "pr": w.pr.to_numpy(), "miles": w.miles.to_numpy(),
                         "flag": w.flag.fillna(0).to_numpy(), "detroit": w.either_detroit.to_numpy(),
                         "y_ka": w.ka_test.to_numpy(), "y_all": w.crashes_test.to_numpy(),
                         "target_years": len(target)}, index=ids)
    return X, meta


def main():
    f = pd.read_pickle(TAB / "segment_year.pkl")
    c = pd.read_pickle(TAB / "crash_level.pkl")
    c = c[c.seg_id.notna()]
    graph = dict(np.load(TAB / "graph_corridor.npz"))
    cols = None
    for name, (hist, target) in WINDOWS.items():
        X, meta = build(f, c, graph, hist, target)
        cols = X.columns if cols is None else cols.union(X.columns)
        pd.to_pickle({"X": X, "meta": meta}, TAB / f"learn_window_{name}.pkl")
        print(name, X.shape, "K/A targets on candidates:", int(meta.y_ka[meta.flag.between(1, 5)].sum()), flush=True)
    for name in WINDOWS:                                   # align columns across windows
        d = pd.read_pickle(TAB / f"learn_window_{name}.pkl")
        d["X"] = d["X"].reindex(columns=cols, fill_value=0.0)
        pd.to_pickle(d, TAB / f"learn_window_{name}.pkl")
    print("features:", len(cols))


if __name__ == "__main__":
    main()

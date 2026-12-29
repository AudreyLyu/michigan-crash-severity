"""Sensitivity of the information tiers to contested field assignments.

  T0 location only   context without the crash's own time (hour, month, weekend, solar elevation)
  T1 + belt use      unbelted occupants moved from T2 to T1 (automatic crash notification can report it)
Temporal split, gradient boosting, seven-county model; Detroit rows scored by the regional model.

Output: outputs/tables/23c_tier_sensitivity.csv
Usage: python analysis/tier_sensitivity.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import severity as sv  # noqa: E402
import tier_robustness as tr  # noqa: E402


def main():
    c = sv.load()
    tiers = list(sv.TIERS.values())
    t0 = tiers[0]
    t1 = {k: t0[k] + tiers[1][k] for k in ("num", "cat")}
    time_fields = {"HOUR", "weekend", "month", "sun_elev"}
    # Prior site history: crashes and K/A crashes on the assigned segment in the three preceding years (per mile).
    sy = pd.read_pickle(sv.TAB / "segment_year.pkl")[["seg_id", "YEAR", "crashes", "ka", "miles"]]
    piv_c = sy.pivot_table(index="seg_id", columns="YEAR", values="crashes", aggfunc="sum").fillna(0)
    piv_k = sy.pivot_table(index="seg_id", columns="YEAR", values="ka", aggfunc="sum").fillna(0)
    miles = sy.groupby("seg_id").miles.first()
    hist = []
    for yr in range(2016, 2026):
        prev = [y for y in range(yr - 3, yr) if y in piv_c.columns]
        h = pd.DataFrame({"seg_id": piv_c.index, "YEAR": yr, "hist_years": len(prev),
                          "hist_crash_rate": (piv_c[prev].sum(axis=1) / miles / max(len(prev), 1)).to_numpy() if prev else np.nan,
                          "hist_ka_rate": (piv_k[prev].sum(axis=1) / miles / max(len(prev), 1)).to_numpy() if prev else np.nan})
        hist.append(h)
    hist = pd.concat(hist)
    c = c.merge(hist, on=["seg_id", "YEAR"], how="left")
    t2 = {k: t1[k] + tiers[2][k] for k in ("num", "cat")}
    specs = {
        "T0 location only": {"num": [x for x in t0["num"] if x not in time_fields], "cat": t0["cat"]},
        "T0 + site history": {"num": t0["num"] + ["hist_years", "hist_crash_rate", "hist_ka_rate"], "cat": t0["cat"]},
        "T1 + belt use": {"num": t1["num"] + ["UNBELTED"], "cat": t1["cat"]},
        "T2 without alcohol and drugs": {"num": [x for x in t2["num"] if x not in ("ALCOHOL", "DRUG")], "cat": t2["cat"]},
    }
    assert len(c) == len(sv.load()), "merge changed the row count"
    y = c.ka.to_numpy()
    tie = np.random.default_rng(sv.SEED).random(len(c))
    train = c.YEAR.le(2023).to_numpy()
    rows = []
    for name, s in specs.items():
        X = tr.matrix(c, s["num"], s["cat"])
        p = tr.gbt().fit(X[train], y[train]).predict_proba(X)[:, 1]
        for scope, m in [("Seven counties", np.ones(len(c), bool)), ("Detroit", c.detroit.eq(1).to_numpy())]:
            test = ~train & m
            e = tr.metrics(y[test], p[test], tie[test])
            rows.append(dict(spec=name, scope=scope, **e))
        print(name, "done", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(sv.TAB / "23c_tier_sensitivity.csv", index=False, float_format="%.5g")
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()

"""Which crash characteristics reverse the apparent effect of darkness when they are left out of the model?

A reversal is a sign change in a lighting coefficient that is significant in both models after Benjamini-Hochberg
control over all scanned indicator x term pairs of one scan. Three scans (seven counties):
  all hours, omission     full all-crash model (time-of-day indicators and every recorded block, deer included);
                          drop one crash-mechanism indicator at a time
  same clock hour, omission   the same model restricted to the same-clock-hour window (hours that are dark in some
                          seasons and light in others) with hour and month effects instead of time-of-day indicators
  same clock hour, forward    a minimal model (lighting, hour, month, year, weekend, county) plus one indicator at a time
Lighting is the officer code (dark-unlit, dark-lit, dawn/dusk vs daylight).

Output: outputs/tables/21b_reversal_scan.csv
Usage: python analysis/population_scan.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import severity as sv  # noqa: E402

TERMS = ["light_dark_unlit", "light_dark_lit", "light_dawn_dusk"]
SCAN = ["DEER", "PEDESTRIAN", "BICYCLE", "MOTORCYCLE", "ALCOHOL", "DRUG", "HITNRUN", "weekend",
        "ctype_single", "surf_snow_ice", "surf_wet", "spd_ge50"]


def bh(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1)
    return out


def finish(rows, label):
    out = pd.DataFrame(rows)
    out["q_a"] = bh(out.p_a)
    out["q_b"] = bh(out.p_b)
    out["reversal"] = (np.sign(out.coef_a) != np.sign(out.coef_b)) & (out.q_a < 0.05) & (out.q_b < 0.05)
    out["scan"] = label
    return out


def main():
    c = sv.load()
    y_all = c.ka.to_numpy()
    T, C, Z = sv.design(c, sv.BLOCKS, county=True, deer=True)
    full = pd.concat([T, C, pd.concat(Z.values(), axis=1)], axis=1)
    outs = []

    # 1. all hours, omission (model a = full, model b = without z)
    X = sm.add_constant(full)
    base = sv.logit(y_all, X, c.day_id.to_numpy())
    rows = []
    for z in SCAN:
        red = sv.logit(y_all, X.drop(columns=[z]), c.day_id.to_numpy())
        for term in TERMS:
            rows.append(dict(indicator=z, term=term, coef_a=base.params[term], p_a=base.pvalues[term],
                             coef_b=red.params[term], p_b=red.pvalues[term]))
    outs.append(finish(rows, "all hours, omission"))
    print("all hours done", flush=True)

    # same-clock-hour window: hours whose darkness share is 5-95% (same rule as the darkness design)
    d = c[c.sun.isin(["dark", "light"])]
    share = d.groupby("HOUR").sun.apply(lambda s: s.eq("dark").mean())
    hours = share[(share > 0.05) & (share < 0.95)].index.tolist()
    m = c.HOUR.isin(hours).to_numpy()
    cs, ys, days = c[m], y_all[m], c.day_id.to_numpy()[m]
    hm = sv.fe(cs, ["HOUR", "month"])
    fullh = sm.add_constant(pd.concat([full[m].drop(columns=list(T.columns)), hm], axis=1))

    # 2. same clock hour, omission
    base = sv.logit(ys, fullh, days)
    rows = []
    for z in SCAN:
        red = sv.logit(ys, fullh.drop(columns=[z]), days)
        for term in TERMS:
            rows.append(dict(indicator=z, term=term, coef_a=base.params[term], p_a=base.pvalues[term],
                             coef_b=red.params[term], p_b=red.pvalues[term]))
    outs.append(finish(rows, "same clock hour, omission"))
    print("same-hour omission done", flush=True)

    # 3. same clock hour, forward (model a = minimal, model b = minimal + z)
    light = Z["Darkness (lighting code)"][m]
    ctrl = full[m][[col for col in C.columns if col != "DEER"]]
    minimal = sm.add_constant(pd.concat([light, ctrl, hm], axis=1))
    small = sv.logit(ys, minimal, days)
    rows = []
    for z in SCAN:
        plus = sv.logit(ys, minimal.assign(**{z: full[m][z].to_numpy()}), days)
        for term in TERMS:
            rows.append(dict(indicator=z, term=term, coef_a=small.params[term], p_a=small.pvalues[term],
                             coef_b=plus.params[term], p_b=plus.pvalues[term]))
    outs.append(finish(rows, "same clock hour, forward"))
    print("same-hour forward done", flush=True)

    out = pd.concat(outs)
    out["OR_a"], out["OR_b"] = np.exp(out.coef_a), np.exp(out.coef_b)
    out.to_csv(sv.TAB / "21b_reversal_scan.csv", index=False, float_format="%.5g")
    pd.set_option("display.width", 220)
    print(out[["scan", "indicator", "term", "OR_a", "OR_b", "q_a", "q_b", "reversal"]].round(3).to_string())


if __name__ == "__main__":
    main()

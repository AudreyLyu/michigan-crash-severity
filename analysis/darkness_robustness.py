"""Robustness of the same-clock-hour darkness design.

  1. Identifying sample: with additive hour and month effects, darkness is identified by month x hour cells
     that contain both dark and light crashes (shoulder months). Count them.
  2. Weather and surface controls added to the same-hour model.
  3. Hour x half-year (Oct-Mar vs Apr-Sep) effects: lets each hour's severity differ by season.
  4. DST windows: crashes within 21 days of a daylight-saving transition, same clock hours; darkness flips at
     the same clock time across the transition. Hour, year-by-transition and weekend effects, linear day trend.

Output: outputs/tables/20b_darkness_robustness.csv
Usage: python analysis/darkness_robustness.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import severity as sv  # noqa: E402

TAB = sv.TAB


def dst_dates(year):
    """US rules since 2007: second Sunday of March, first Sunday of November."""
    march = pd.date_range(f"{year}-03-01", f"{year}-03-31")
    nov = pd.date_range(f"{year}-11-01", f"{year}-11-30")
    return march[march.weekday == 6][1], nov[nov.weekday == 6][0]


def fit(g, extra_fe, label, scope, group, cont=()):
    X = sm.add_constant(pd.concat([g[["dark", "weekend", *cont]].astype(float), sv.fe(g, extra_fe)], axis=1))
    res = sv.logit(g.ka.to_numpy(), X, g.day_id.to_numpy())
    rd = res.get_margeff(at="overall", dummy=True).summary_frame().loc["dark"]
    return sv.ci_row(res, "dark", scope=scope, group=group, spec=label, n=len(g), ka=int(g.ka.sum()),
                     n_dark=int(g.dark.sum()), rd_pp=100 * rd["dy/dx"], rd_lo=100 * rd["Conf. Int. Low"],
                     rd_hi=100 * rd["Cont. Int. Hi."], ka_pct_light=100 * g.ka[g.dark.eq(0)].mean(),
                     ka_pct_dark=100 * g.ka[g.dark.eq(1)].mean())


def main():
    c = sv.load()
    c["date"] = pd.to_datetime(c["date"])
    rows = []
    for scope, d in sv.scopes(c):
        d = d[d.DEER.eq(0) & d.sun.isin(["dark", "light"])].copy()
        share = d.groupby("HOUR").sun.apply(lambda s: s.eq("dark").mean())
        hours = share[(share > 0.05) & (share < 0.95)].index.tolist()
        s = d[d.HOUR.isin(hours)].assign(dark=lambda x: x.sun.eq("dark").astype(float))
        s["halfyear"] = np.where(s.month.isin([10, 11, 12, 1, 2, 3]), "winter", "summer")
        s["hour_x_half"] = s.HOUR.astype(int).astype(str) + "_" + s.halfyear
        base = ["HOUR", "month", "YEAR"] + (["county"] if scope != "Detroit" else [])
        for group, g in [("pedestrian", s[s.PEDESTRIAN.eq(1)]), ("non-pedestrian", s[s.PEDESTRIAN.eq(0)])]:
            mixed = g.groupby(["month", "HOUR"]).dark.transform(lambda x: 0 < x.mean() < 1)
            rows.append(dict(scope=scope, group=group, spec="identifying sample (month x hour cells with both)",
                             n=len(g), ka=int(g.ka.sum()), n_mixed=int(mixed.sum()), ka_mixed=int(g.ka[mixed].sum())))
            rows.append(fit(g, base, "main (hour, month, year FE)", scope, group))
            rows.append(fit(g, base + ["wx", "surf"], "+ weather and surface", scope, group))
            rows.append(fit(g, ["hour_x_half", "month", "YEAR"] + base[3:], "hour x half-year FE", scope, group))
        # DST windows (+/- 21 days), same clock hours.
        w = []
        for yr in range(2016, 2026):
            for kind, day in zip(["spring", "fall"], dst_dates(yr)):
                m = (s.date - day).dt.days
                sel = s[m.abs().le(21)].assign(trans=f"{yr}_{kind}", days=m[m.abs().le(21)] / 21.0)
                w.append(sel)
        w = pd.concat(w)
        flip = w.groupby("HOUR").dark.transform(lambda x: 0.02 < x.mean() < 0.98)    # hours whose light state changes
        w = w[flip]
        for group, g in [("pedestrian", w[w.PEDESTRIAN.eq(1)]), ("non-pedestrian", w[w.PEDESTRIAN.eq(0)])]:
            try:
                rows.append(fit(g, ["HOUR", "trans"], "DST windows (+/-21 days)", scope, group, cont=("days",)))
            except Exception as e:          # small samples can fail; record rather than hide
                rows.append(dict(scope=scope, group=group, spec="DST windows (+/-21 days)", n=len(g),
                                 ka=int(g.ka.sum()), note=f"not estimable: {e}"))
        print(scope, "done", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(TAB / "20b_darkness_robustness.csv", index=False, float_format="%.5g")
    pd.set_option("display.width", 250)
    print(out[[c for c in ["scope", "group", "spec", "n", "ka", "n_mixed", "OR", "lo", "hi", "rd_pp", "rd_lo", "rd_hi"]
               if c in out]].round(3).to_string())


if __name__ == "__main__":
    main()

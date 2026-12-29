"""Descriptive profile for H1: share of crashes with a fatal or serious (K/A) injury by hour of day.

Counts only (no model). Crashes with a recorded hour; Detroit = the crash's reported community.
Outputs: outputs/tables/24_hourly_ka.csv (hour x scope, Wilson 95% intervals)
         outputs/tables/24_night_midday.csv (night 22:00-05:59, midday 10:00-14:59, all hours)
Usage: python analysis/hourly_profile.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "outputs" / "tables"


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return mid - half, mid + half


def main():
    c = pd.read_pickle(TAB / "crash_level.pkl")
    c = c[c.valid_hour].copy()
    c["hour"] = c.HOUR.astype(int)
    hourly, periods = [], []
    for scope, d in [("Seven counties", c), ("Detroit", c[c.detroit == 1])]:
        g = d.groupby("hour").ka.agg(n="size", ka="sum").reset_index()
        lo, hi = wilson(g.ka.to_numpy(), g.n.to_numpy())
        hourly.append(g.assign(scope=scope, share=g.ka / g.n, lo=lo, hi=hi))
        night = d.hour.ge(22) | d.hour.le(5)
        midday = d.hour.between(10, 14)
        for period, m in [("night", night), ("midday", midday), ("all", pd.Series(True, index=d.index))]:
            k, n = int(d.ka[m].sum()), int(m.sum())
            periods.append(dict(scope=scope, period=period, n=n, ka=k, share=k / n,
                                pct_of_crashes=n / len(d), pct_of_ka=k / int(d.ka.sum()),
                                k_fatal=int(d.k[m].sum()), pct_of_fatal=int(d.k[m].sum()) / int(d.k.sum())))
    pd.concat(hourly)[["scope", "hour", "n", "ka", "share", "lo", "hi"]].to_csv(TAB / "24_hourly_ka.csv", index=False)
    pd.DataFrame(periods).to_csv(TAB / "24_night_midday.csv", index=False)
    print(pd.DataFrame(periods).to_string())


if __name__ == "__main__":
    main()

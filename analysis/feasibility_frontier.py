"""Feasibility-need frontier for the road-diet screen.

A planner selects candidate segments up to a mileage budget. Two objectives compete: feasibility (the screen's
category; 1 = best) and need (future K/A crashes captured). We trace the frontier of rankings that mix them:

    score_lambda = log(EB all-crash density) - lambda * category        (lambda >= 0)

lambda = 0 is pure EB; lambda -> infinity is "category first, EB within category" (the two-stage rule). For each
lambda and budget we record the K/A captured (2021-25) and the mean category / share in categories 1-2 of the
selected miles. The screen's own order (random within category) is plotted against this frontier.

Outputs: outputs/tables/16_feasibility_frontier.csv, 16_two_stage.csv
Usage: python analysis/feasibility_frontier.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import screen_robustness as sr  # noqa: E402
import screen_validation as sv  # noqa: E402

TAB = sv.TAB
rng = np.random.default_rng(6002)
LAMBDAS = [0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10, 1e6]


def select(score, miles, b, tie):
    order = np.lexsort((tie, -score))
    return order[np.cumsum(miles[order]) <= b * miles.sum() + 1e-12]


def main():
    f = pd.read_pickle(TAB / "segment_year.pkl")
    seg = sv.segment_frame(f)
    seg["eb_all"] = sr.eb(seg, "crashes_train", 5)
    cand = seg[seg.flag.between(1, 5)].reset_index(drop=True)
    miles = cand.miles.to_numpy()
    flag = cand.flag.to_numpy().astype(float)
    ka = cand.ka_test.to_numpy().astype(float)
    dens = np.log(cand.eb_all.to_numpy() / miles)
    rows, two = [], []
    for scope, m in [("Seven counties", np.ones(len(cand), bool)), ("Detroit", cand.either_detroit.eq(1).to_numpy())]:
        idx = np.flatnonzero(m)
        mi, fl, k, de = miles[idx], flag[idx], ka[idx], dens[idx]
        for b in (0.10, 0.20):
            for lam in LAMBDAS:
                take = select(de - lam * fl, mi, b, rng.random(len(idx)))
                rows.append(dict(scope=scope, budget=b, ranking="EB with feasibility penalty", lam=lam,
                                 captured=k[take].sum() / k.sum(), mean_category=np.average(fl[take], weights=mi[take]),
                                 share_cat12=mi[take][fl[take] <= 2].sum() / mi[take].sum()))
            caps, mcat, s12 = [], [], []
            for _ in range(200):                                          # screen order, random within category
                take = select(-fl, mi, b, rng.random(len(idx)))
                caps.append(k[take].sum() / k.sum())
                mcat.append(np.average(fl[take], weights=mi[take]))
                s12.append(mi[take][fl[take] <= 2].sum() / mi[take].sum())
            rows.append(dict(scope=scope, budget=b, ranking="screen order (random within category)", lam=np.nan,
                             captured=np.mean(caps), mean_category=np.mean(mcat), share_cat12=np.mean(s12)))
            # Two-stage rules: restrict to the most feasible categories, rank by EB within them.
            for cats, label in [((1,), "category 1 only, EB-ranked"), ((1, 2), "categories 1-2, EB-ranked")]:
                elig = np.isin(fl, cats)
                if mi[elig].sum() < b * mi.sum():
                    continue                                              # budget exceeds the eligible miles
                score = np.where(elig, de, -np.inf)
                take = select(score, mi, b, rng.random(len(idx)))
                two.append(dict(scope=scope, budget=b, rule=label, captured=k[take].sum() / k.sum(),
                                eligible_share_of_miles=mi[elig].sum() / mi.sum()))
        print(scope, "done", flush=True)
    pd.DataFrame(rows).to_csv(TAB / "16_feasibility_frontier.csv", index=False, float_format="%.5g")
    pd.DataFrame(two).to_csv(TAB / "16_two_stage.csv", index=False, float_format="%.5g")
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).round(3).to_string())
    print(pd.DataFrame(two).round(3).to_string())


if __name__ == "__main__":
    main()

"""Further checks of the road-diet screen test.

  1. Noise ceiling. The realized-outcome oracle ranks by the very counts it is scored on, so it overstates what
     any ex-ante ranking can reach. We draw each segment's true 2021-25 K/A expectation from its NB2/EB posterior
     (fitted on 2016-2025 totals), simulate counts, and score a ranking by the true expectation on them.
  2. Dominance at equal feasibility under each robustness variant: EB within category 1 vs the screen order
     (centreline budgets, pre-COVID hold-out, expected-benefit targets).
  3. Where the budget goes: share of the selected miles (10% budget, seven counties) that lie in Detroit,
     against Detroit's share of candidate miles and of future K/A crashes.
  4. A machine-learning comparator: Poisson gradient boosting on road attributes and 3-year crash history,
     trained to predict the following 2 years (history 2016-18 -> 2019-20) and applied to history 2018-20.

Output: outputs/tables/17_screen_extensions.csv
Usage: python analysis/screen_extensions.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import roadway as rw  # noqa: E402
import screen_robustness as sr  # noqa: E402
import screen_validation as sv  # noqa: E402

TAB = sv.TAB
rng = np.random.default_rng(6003)
SIMS = 500


def select(score, length, b, tie):
    order = np.lexsort((tie, -score))
    return order[np.cumsum(length[order]) <= b * length.sum() + 1e-12]


def cap(score, length, y, b, draws=1):
    return float(np.mean([y[select(score, length, b, rng.random(len(score)))].sum() / y.sum() for _ in range(draws)]))


def main():
    f = pd.read_pickle(TAB / "segment_year.pkl")
    rows = []
    seg = sv.segment_frame(f)
    seg["eb_all"] = sr.eb(seg, "crashes_train", 5)
    # --- 1. noise ceiling: posterior of each segment's 10-year K/A expectation (all corridor segments) ---
    full = seg.assign(ka_all=seg.ka_train + seg.ka_test)
    mu10, a10 = sr.spf(full, "ka_all", 10)
    shape = 1 / a10 + full.ka_all.to_numpy()
    scale = a10 * mu10 / (1 + a10 * mu10)
    cmask = full.flag.between(1, 5).to_numpy()
    for scope, smask in [("Seven counties", cmask), ("Detroit", cmask & full.either_detroit.eq(1).to_numpy())]:
        idx = np.flatnonzero(smask)
        miles = full.miles.to_numpy()[idx]
        for b in (0.10, 0.20):
            caps = []
            for _ in range(SIMS):
                theta = rng.gamma(shape[idx], scale[idx]) / 2            # true expectation for 5 of the 10 years
                ysim = rng.poisson(theta)
                if ysim.sum() == 0:
                    continue
                take = select(theta / miles, miles, b, rng.random(len(idx)))
                caps.append(ysim[take].sum() / ysim.sum())
            rows.append(dict(analysis="noise ceiling", scope=scope, budget=b, variant="true-rate oracle",
                             captured=np.mean(caps), lo=np.quantile(caps, 0.025), hi=np.quantile(caps, 0.975)))
    print("ceiling done", flush=True)
    # --- 1b. ceiling sensitivity to the dispersion parameter, and a posterior-predictive check ---
    cidx = np.flatnonzero(cmask)
    miles_c = full.miles.to_numpy()[cidx]
    ka_all = full.ka_all.to_numpy()
    for k in (0.5, 2.0):
        a_k = a10 * k
        sh_k, sc_k = 1 / a_k + ka_all, a_k * mu10 / (1 + a_k * mu10)
        caps = []
        for _ in range(200):
            theta = rng.gamma(sh_k[cidx], sc_k[cidx]) / 2
            ysim = rng.poisson(theta)
            take = select(theta / miles_c, miles_c, 0.10, rng.random(len(cidx)))
            caps.append(ysim[take].sum() / ysim.sum())
        rows.append(dict(analysis="noise ceiling sensitivity", scope="Seven counties", budget=0.10,
                         variant=f"dispersion x{k:g}", captured=np.mean(caps)))
    # Simulate 2016-20 and 2021-25 counts from the same posterior, rank by EB on the simulated first period (SPF mean
    # and dispersion fixed at their fitted values) and score on the second: does the simulated world reproduce the
    # observed EB K/A capture? If it exceeds it, the simulation (and the ceiling) is optimistic.
    mu5 = mu10 / 2
    w5 = 1 / (1 + a10 * mu5)
    caps = []
    for _ in range(200):
        theta = rng.gamma(shape, scale) / 2
        ytr, yte = rng.poisson(theta), rng.poisson(theta)
        ebk = w5 * mu5 + (1 - w5) * ytr
        take = select(ebk[cidx] / miles_c, miles_c, 0.10, rng.random(len(cidx)))
        caps.append(yte[cidx][take].sum() / yte[cidx].sum())
    rows.append(dict(analysis="posterior predictive", scope="Seven counties", budget=0.10,
                     variant="EB K/A on simulated data", captured=np.mean(caps), lo=np.quantile(caps, 0.025),
                     hi=np.quantile(caps, 0.975)))
    print("ceiling checks done", flush=True)

    # --- 2. dominance at equal feasibility under each variant ---
    cand = seg[seg.flag.between(1, 5)].reset_index(drop=True)
    miles = cand.miles.to_numpy()
    fl = cand.flag.to_numpy().astype(float)
    centre = np.where(cand.trafalign.isin(["+", "-"]).to_numpy(), 0.5 * miles, miles)
    v = cand.lane_vol.to_numpy()
    ka = cand.ka_test.to_numpy().astype(float)
    dens = cand.eb_all.to_numpy() / miles
    variants = {"main (carriageway miles)": (miles, ka, dens),
                "centreline-mile budget": (centre, ka, cand.eb_all.to_numpy() / centre)}
    for sch in sr.SCHEDULES:
        variants[f"benefit target, {sch}"] = (miles, ka * sr.reduction(v, sch), dens * sr.reduction(v, sch))
    for scope, m in [("Seven counties", np.ones(len(cand), bool)), ("Detroit", cand.either_detroit.eq(1).to_numpy())]:
        idx = np.flatnonzero(m)
        for name, (length, y, score) in variants.items():
            screen = cap(-fl[idx], length[idx], y[idx], 0.10, draws=200)
            within = cap(np.where(fl[idx] == 1, score[idx], -np.inf), length[idx], y[idx], 0.10)
            rows.append(dict(analysis="dominance at equal feasibility", scope=scope, budget=0.10, variant=name,
                             screen=screen, eb_within_cat1=within, captured=within))
    pre = sr.window_frame(f, [2016, 2017], [2018, 2019])
    pre["eb_all"] = sr.eb(pre, "crashes_train", 2)
    pc = pre[pre.flag.between(1, 5)].reset_index(drop=True)
    for scope, m in [("Seven counties", np.ones(len(pc), bool)), ("Detroit", pc.either_detroit.eq(1).to_numpy())]:
        idx = np.flatnonzero(m)
        pm, pf, py = pc.miles.to_numpy()[idx], pc.flag.to_numpy()[idx].astype(float), pc.ka_test.to_numpy()[idx].astype(float)
        screen = cap(-pf, pm, py, 0.10, draws=200)
        within = cap(np.where(pf == 1, pc.eb_all.to_numpy()[idx] / pm, -np.inf), pm, py, 0.10)
        rows.append(dict(analysis="dominance at equal feasibility", scope=scope, budget=0.10,
                         variant="pre-COVID hold-out", screen=screen, eb_within_cat1=within, captured=within))
    print("dominance done", flush=True)

    # --- 3. where the budget goes (seven counties, 10% of candidate miles) ---
    det = cand.either_detroit.eq(1).to_numpy()
    rows.append(dict(analysis="Detroit share", scope="Seven counties", variant="candidate miles",
                     captured=miles[det].sum() / miles.sum()))
    rows.append(dict(analysis="Detroit share", scope="Seven counties", variant="future K/A crashes",
                     captured=ka[det].sum() / ka.sum()))
    for name, score, draws in [("screen order", -fl, 200), ("EB, all crashes", dens, 1),
                               ("EB within category 1", np.where(fl == 1, dens, -np.inf), 1)]:
        shares, det_ka, cap_share = [], [], []
        for _ in range(draws):
            take = select(score, miles, 0.10, rng.random(len(cand)))
            shares.append(miles[take][det[take]].sum() / miles[take].sum())
            det_ka.append(ka[take][det[take]].sum())
            cap_share.append(ka[take][det[take]].sum() / ka[take].sum())
        rows.append(dict(analysis="Detroit share", scope="Seven counties", variant=f"selected miles, {name}",
                         captured=float(np.mean(shares))))
        rows.append(dict(analysis="Detroit share", scope="Seven counties", variant=f"Detroit K/A reached, {name}",
                         captured=float(np.mean(det_ka))))
        rows.append(dict(analysis="Detroit share", scope="Seven counties", variant=f"Detroit share of captured K/A, {name}",
                         captured=float(np.mean(cap_share))))
    rows.append(dict(analysis="Detroit share", scope="Seven counties", variant="Detroit future K/A crashes (count)",
                     captured=float(ka[det].sum())))
    # route bootstrap of the Detroit reach ratios (single random tie draw per replicate)
    routes = pd.factorize(cand.pr)[0]
    groups = [np.flatnonzero(routes == r) for r in range(routes.max() + 1)]
    r_two, r_eb = [], []
    for _ in range(200):
        pk = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])

        def reach(score):
            t = pk[select(score[pk], miles[pk], 0.10, rng.random(len(pk)))]
            return ka[t][det[t]].sum()
        base = reach(-fl)
        if base > 0:
            r_two.append(reach(np.where(fl == 1, dens, -np.inf)) / base)
            r_eb.append(reach(dens) / base)
    for name, rr in [("EB within category 1 / screen", r_two), ("EB, all crashes / screen", r_eb)]:
        rows.append(dict(analysis="Detroit reach ratio", scope="Seven counties", variant=name,
                         lo=np.quantile(rr, 0.025), hi=np.quantile(rr, 0.975), captured=np.median(rr)))

    # --- 4. Poisson gradient boosting comparator ---
    def features(w):
        X = rw.road_covariates(w, "pav_prev_seg")
        X = X.join(pd.get_dummies(rw.semcog_county(w.countyl), prefix="county", dtype=float))
        X["detroit"] = w.either_detroit.astype(float)
        X["lane_vol"] = w.lane_vol
        X["flag"] = w.flag.fillna(0)
        X["log_miles"] = np.log(w.miles)
        X["crash_rate_hist"] = w.crashes_train / (3 * w.miles)
        X["ka_rate_hist"] = w.ka_train / (3 * w.miles)
        return X.astype(float)

    tr = sr.window_frame(f, [2016, 2017, 2018], [2019, 2020])
    ap = sr.window_frame(f, [2018, 2019, 2020], list(range(2021, 2026)))
    Xtr, Xap = features(tr), features(ap)
    Xap = Xap.reindex(columns=Xtr.columns, fill_value=0.0)
    gbm = HistGradientBoostingRegressor(loss="poisson", max_iter=300, learning_rate=0.05, random_state=0)
    gbm.fit(Xtr, tr.ka_test / (2 * tr.miles), sample_weight=2 * tr.miles)
    ap["gbm"] = gbm.predict(Xap)
    ap["eb3"] = sr.eb(ap, "crashes_train", 3)                    # EB on the same 3-year history as the GBM
    ac = ap[ap.flag.between(1, 5)].reset_index(drop=True)
    for scope, m in [("Seven counties", np.ones(len(ac), bool)), ("Detroit", ac.either_detroit.eq(1).to_numpy())]:
        idx = np.flatnonzero(m)
        for b in (0.10, 0.20):
            rows.append(dict(analysis="ML comparator", scope=scope, budget=b, variant="Poisson gradient boosting",
                             captured=cap(ac.gbm.to_numpy()[idx], ac.miles.to_numpy()[idx],
                                          ac.ka_test.to_numpy()[idx].astype(float), b)))
            rows.append(dict(analysis="ML comparator", scope=scope, budget=b, variant="EB, same 3-year history",
                             captured=cap(ac.eb3.to_numpy()[idx] / ac.miles.to_numpy()[idx], ac.miles.to_numpy()[idx],
                                          ac.ka_test.to_numpy()[idx].astype(float), b)))
    out = pd.DataFrame(rows)
    out.to_csv(TAB / "17_screen_extensions.csv", index=False, float_format="%.5g")
    pd.set_option("display.width", 220)
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()

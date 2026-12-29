"""Robustness of the road-diet screen test.

Questions:
  1. Definition of need. The main test scores rankings by future K/A crashes per carriageway mile. Here we add
     (a) K/A per 100 M vehicle-miles by category, (b) a rate-based ranking, (c) an "expected benefit" target, i.e.
     future K/A times an illustrative road-diet crash reduction that shrinks with volume, (d) an oracle ranking.
  2. Budget unit. Each carriageway of a divided road is its own segment; budgets in centreline miles count
     directional segments at half their length.
  3. Pre-COVID hold-out: rank on 2016-2017, score on 2018-2019 (SPF/EB refitted on the two training years).
  4. Volume-free EB: SPF without modeled volume (bounds the look-ahead from the undated volume scenario).
  5. SPF uncertainty: refit SPF/EB inside each route-bootstrap replicate (seven counties).
  6. Exposure: does the candidate IRR shrink once log lanes are added (total traffic at equal per-lane volume)?

Outputs: outputs/tables/15_screen_robustness.csv, 15_screen_category_rates.csv, 15_screen_spf_bootstrap.csv,
         15_candidate_irr_lanes.csv
Usage: python analysis/screen_robustness.py [--boot 100]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import roadway as rw  # noqa: E402
import screen_validation as sv  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "outputs" / "tables"
t0 = time.time()
rng = np.random.default_rng(6001)


def log(msg):
    print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)


def window_frame(f, train_years, test_years):
    c = rw.corridor_segments(f)
    static = c[c.YEAR.eq(2022)].drop(columns=["YEAR", "crashes", "ka", "pav_prev_seg", "pav_prev_cov"]).set_index("seg_id")
    tr, te = c[c.YEAR.isin(train_years)], c[c.YEAR.isin(test_years)]
    seg = static.join(tr.groupby("seg_id")[["crashes", "ka"]].sum().add_suffix("_train"))
    seg = seg.join(te.groupby("seg_id")[["crashes", "ka"]].sum().add_suffix("_test"))
    seg = seg.join(tr.groupby("seg_id").pav_prev_seg.mean())
    return seg.reset_index()


def design(seg, volume=True, lanes=False):
    X = rw.road_covariates(seg, "pav_prev_seg")
    if not volume:
        X = X.drop(columns=["log_lv", "eligible_x_log_lv"])
    if lanes:
        X["log_lanes"] = np.log(lanes_filled(seg))
    X = X.join(pd.get_dummies(rw.semcog_county(seg.countyl), prefix="county", dtype=float).drop(columns="county_Wayne"))
    X["detroit"] = seg.either_detroit.astype(float)
    return X


def spf(seg, outcome, years, volume=True):
    X = design(seg, volume)
    off = np.log(years * seg.miles.to_numpy())
    res = rw.fit_nb(seg[outcome].to_numpy(), X, off, pd.factorize(seg.pr)[0])
    mu = np.asarray(res.predict(sm.add_constant(X), offset=off))
    return mu, float(res.params["alpha"])


def eb(seg, outcome, years, volume=True):
    mu, a = spf(seg, outcome, years, volume)
    w = 1 / (1 + a * mu)
    return w * mu + (1 - w) * seg[outcome].to_numpy()


def lanes_filled(seg):
    lanes = seg.pav_lanes_seg.astype(float)
    directional = seg.trafalign.isin(["+", "-"])
    fill = np.where(directional, lanes[directional].median(), lanes[~directional].median())
    return lanes.fillna(pd.Series(fill, index=seg.index)).clip(lower=1).to_numpy()


def reduction(v, schedule):
    """Illustrative road-diet K/A reduction by modeled volume per lane (fraction of crashes prevented).
    Endpoints span the 19-47% reductions reported in before-after studies, larger at lower volume."""
    lo_v, hi_v = 1500.0, 6000.0
    x = np.clip((np.log(v) - np.log(lo_v)) / (np.log(hi_v) - np.log(lo_v)), 0, 1)
    if schedule == "constant":
        return np.full_like(v, 0.29, dtype=float)
    if schedule == "moderate decline (47% to 19%)":
        return 0.47 + (0.19 - 0.47) * x
    if schedule == "steep decline (47% to 0%)":
        return 0.47 * (1 - x)
    raise ValueError(schedule)


SCHEDULES = ["moderate decline (47% to 19%)", "steep decline (47% to 0%)"]


def cap_mean(score, length, target, b, draws):
    return float(np.mean([sv.capture(score, length, target, b, rng.random(len(score))) for _ in range(draws)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=100)
    args = ap.parse_args()
    f = pd.read_pickle(TAB / "segment_year.pkl")

    # ---------------- main windows (2016-20 -> 2021-25) -------------------------------------------------------
    seg = sv.segment_frame(f)
    seg["eb_all"] = eb(seg, "crashes_train", 5)
    seg["eb_all_novol"] = eb(seg, "crashes_train", 5, volume=False)
    log("main-window SPFs fitted")
    cand = seg[seg.flag.between(1, 5)].reset_index(drop=True)
    miles = cand.miles.to_numpy()
    directional = cand.trafalign.isin(["+", "-"]).to_numpy()
    centre = np.where(directional, 0.5 * miles, miles)
    lanes = lanes_filled(cand)
    vmt_train = cand.lane_vol.to_numpy() * lanes * 365 * 5 * miles          # vehicle-miles, 2016-2020
    vmt_test = vmt_train                                                    # same modeled volume, 2021-2025
    v = cand.lane_vol.to_numpy()

    # Category profile: K/A per carriageway mile, per centreline mile and per 100 M vehicle-miles (2021-2025).
    prof = []
    for scope, m in [("Seven counties", np.ones(len(cand), bool)), ("Detroit", cand.either_detroit.eq(1).to_numpy())]:
        for k in range(1, 6):
            s = m & (cand.flag.to_numpy() == k)
            prof.append(dict(scope=scope, flag=k, miles=miles[s].sum(), centreline_miles=centre[s].sum(),
                             directional_share_of_miles=miles[s & directional].sum() / miles[s].sum(),
                             ka_test=int(cand.ka_test.to_numpy()[s].sum()),
                             ka_per_100_mile_years=100 * cand.ka_test.to_numpy()[s].sum() / (5 * miles[s].sum()),
                             ka_per_100_centreline_mile_years=100 * cand.ka_test.to_numpy()[s].sum() / (5 * centre[s].sum()),
                             ka_per_100M_vmt=1e8 * cand.ka_test.to_numpy()[s].sum() / vmt_test[s].sum()))
    pd.DataFrame(prof).to_csv(TAB / "15_screen_category_rates.csv", index=False, float_format="%.5g")

    scores = {
        "screen order (random within category)": -cand.flag.to_numpy().astype(float),
        "Empirical Bayes, all crashes": cand.eb_all.to_numpy() / miles,
        "Empirical Bayes, all crashes, SPF without volume": cand.eb_all_novol.to_numpy() / miles,
        "K/A per vehicle-mile, 2016-20": cand.ka_train.to_numpy() / vmt_train,
        "oracle (realised 2021-25 K/A per mile)": cand.ka_test.to_numpy() / miles,
    }
    for sch in SCHEDULES:
        scores[f"EB all crashes x reduction, {sch}"] = cand.eb_all.to_numpy() * reduction(v, sch) / miles
    targets = {"K/A crashes": cand.ka_test.to_numpy().astype(float)}
    for sch in SCHEDULES:
        targets[f"K/A prevented, {sch}"] = cand.ka_test.to_numpy() * reduction(v, sch)

    rows = []
    for scope, m in [("Seven counties", np.ones(len(cand), bool)), ("Detroit", cand.either_detroit.eq(1).to_numpy())]:
        idx = np.flatnonzero(m)
        for unit, length in [("carriageway miles", miles), ("centreline miles", centre)]:
            for tname, target in targets.items():
                for name, score in scores.items():
                    if name.startswith("oracle") and tname != "K/A crashes":
                        continue
                    draws = 200 if name.startswith("screen order") else 1
                    for b in (0.10, 0.20):
                        # Per-mile scores rank by density; with centreline budgets, density per centreline mile.
                        sc = score[idx] * (length[idx] / miles[idx]) ** -1 if unit == "centreline miles" and \
                            not name.startswith("screen") and not name.startswith("K/A per vehicle") else score[idx]
                        rows.append(dict(analysis="need definition and budget unit", scope=scope, budget_unit=unit,
                                         target=tname, ranking=name, budget_share=b,
                                         captured_share=cap_mean(sc, length[idx], target[idx], b, draws)))
    log("need definitions scored")

    # ---------------- pre-COVID hold-out (2016-17 -> 2018-19) -------------------------------------------------
    pre = window_frame(f, [2016, 2017], [2018, 2019])
    pre["eb_all"] = eb(pre, "crashes_train", 2)
    pc = pre[pre.flag.between(1, 5)].reset_index(drop=True)
    pm = pc.miles.to_numpy()
    for scope, m in [("Seven counties", np.ones(len(pc), bool)), ("Detroit", pc.either_detroit.eq(1).to_numpy())]:
        idx = np.flatnonzero(m)
        for name, score in [("screen order (random within category)", -pc.flag.to_numpy().astype(float)),
                            ("K/A history", pc.ka_train.to_numpy() / pm),
                            ("Empirical Bayes, all crashes", pc.eb_all.to_numpy() / pm)]:
            draws = 200 if name.startswith("screen") else 1
            for b in (0.10, 0.20):
                rows.append(dict(analysis="pre-COVID hold-out 2016-17 -> 2018-19", scope=scope,
                                 budget_unit="carriageway miles", target="K/A crashes", ranking=name, budget_share=b,
                                 captured_share=cap_mean(score[idx], pm[idx], pc.ka_test.to_numpy()[idx].astype(float),
                                                         b, draws)))
    log("pre-COVID hold-out scored")
    pd.DataFrame(rows).to_csv(TAB / "15_screen_robustness.csv", index=False, float_format="%.5g")

    # ---------------- exposure: candidate IRR with and without log lanes (segment totals 2016-2025) ----------
    tot = seg.assign(crashes_all=seg.crashes_train + seg.crashes_test, ka_all=seg.ka_train + seg.ka_test)
    irr = []
    for outcome in ["crashes_all", "ka_all"]:
        for with_lanes in (False, True):
            X = design(tot, lanes=with_lanes)
            res = rw.fit_nb(tot[outcome].to_numpy(), X, np.log(10 * tot.miles.to_numpy()), pd.factorize(tot.pr)[0])
            ci_ = res.conf_int().loc["eligible"]
            irr.append(dict(outcome=outcome, log_lanes=with_lanes, irr_candidate=np.exp(res.params["eligible"]),
                            lo=np.exp(ci_[0]), hi=np.exp(ci_[1]),
                            lanes_coef=res.params.get("log_lanes", np.nan)))
    pd.DataFrame(irr).to_csv(TAB / "15_candidate_irr_lanes.csv", index=False, float_format="%.5g")
    log("lanes check done")

    # ---------------- SPF refitted inside each route-bootstrap replicate (seven counties) ----------------------
    routes = pd.factorize(seg.pr)[0]
    groups = [np.flatnonzero(routes == r) for r in range(routes.max() + 1)]
    boot = []
    for r in range(args.boot):
        take = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        bs = seg.iloc[take].reset_index(drop=True)
        try:
            bs["eb_all"] = eb(bs, "crashes_train", 5)
        except (RuntimeError, ValueError):
            continue
        bc = bs[bs.flag.between(1, 5)].reset_index(drop=True)
        bm = bc.miles.to_numpy()
        tgt = bc.ka_test.to_numpy().astype(float)
        for b in (0.10, 0.20):
            e = sv.capture(bc.eb_all.to_numpy() / bm, bm, tgt, b, rng.random(len(bc)))
            s = sv.capture(-bc.flag.to_numpy().astype(float), bm, tgt, b, rng.random(len(bc)))
            boot.append(dict(replicate=r, budget_share=b, eb_all=e, screen=s, diff=e - s))
        if (r + 1) % 20 == 0:
            log(f"SPF-refit bootstrap {r + 1}/{args.boot}")
    pd.DataFrame(boot).to_csv(TAB / "15_screen_spf_bootstrap.csv", index=False, float_format="%.5g")
    log("done")


if __name__ == "__main__":
    main()

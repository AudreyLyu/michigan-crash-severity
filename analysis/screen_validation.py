"""Does the public road-diet screen point at future fatal/serious harm?

Population: corridor-frame segments that SEMCOG screens as road-diet candidates (flags 1-5).
Rank segments with information from 2016-2020 only, then score each ranking by the share of
2021-2025 K/A crashes (and all crashes) on the segments that make up the top b% of screened miles.

Rankings (score per mile, descending, unless noted):
  random          expected capture = b (reference line)
  screen order    SEMCOG flag 1 ("best") first; within a category the screen gives no order, so the primary
                  version averages over 200 random within-category orders (variant: lowest volume first)
  lane volume     busiest per-lane volume first
  K/A history     observed 2016-2020 K/A per mile
  SPF             NB K/A safety performance function prediction (fitted on all corridor segments, 2016-2020)
  EB K/A          Empirical Bayes: w*mu + (1-w)*observed, w = 1/(1 + alpha*mu) (Hauer)
  EB all crashes  Empirical Bayes on total crashes (common screening practice), evaluated on future K/A
Ties (equal scores, e.g. zero K/A history or one modeled volume per screen line) are broken at random and point
estimates average over 200 tie draws. Uncertainty: 200 route-cluster bootstrap resamples of the evaluation pool,
with the SPF/EB fits held fixed (analysis/screen_robustness.py refits them inside the bootstrap).

Usage: python analysis/screen_validation.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import roadway as rw  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "outputs" / "tables"
BUDGETS = [0.05, 0.10, 0.20, 0.30]
B = 200
t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)


def segment_frame(f: pd.DataFrame) -> pd.DataFrame:
    c = rw.corridor_segments(f)
    early, late = c[c.YEAR.le(2020)], c[c.YEAR.ge(2021)]
    static = c[c.YEAR.eq(2022)].drop(columns=["YEAR", "crashes", "ka", "pav_prev_seg", "pav_prev_cov"]).set_index("seg_id")
    seg = static.join(early.groupby("seg_id")[["crashes", "ka"]].sum().add_suffix("_train"))
    seg = seg.join(late.groupby("seg_id")[["crashes", "ka"]].sum().add_suffix("_test"))
    seg = seg.join(early.groupby("seg_id").pav_prev_seg.mean())
    return seg.reset_index()


def spf(seg: pd.DataFrame, outcome: str):
    """NB2 SPF on 2016-2020 totals for all corridor segments; offset log(5 * miles)."""
    X = rw.road_covariates(seg, "pav_prev_seg")
    X = X.join(pd.get_dummies(rw.semcog_county(seg.countyl), prefix="county", dtype=float).drop(columns="county_Wayne"))
    X["detroit"] = seg.either_detroit.astype(float)
    res = rw.fit_nb(seg[outcome].to_numpy(), X, np.log(5 * seg.miles.to_numpy()), pd.factorize(seg.pr)[0])
    mu = res.predict(sm.add_constant(X), offset=np.log(5 * seg.miles.to_numpy()))
    return np.asarray(mu), float(res.params["alpha"]), res.convergence_note


def capture_curve(score, miles, target, budgets, tie):
    """Captured share at every budget from one ordering (same rule as capture())."""
    order = np.lexsort((tie, -score))
    cum = np.cumsum(miles[order])
    tgt = np.cumsum(target[order])
    k = np.searchsorted(cum, budgets * miles.sum() + 1e-12, side="right")
    return np.where(k > 0, tgt[np.maximum(k - 1, 0)], 0.0) / target.sum()


def capture(score: np.ndarray, miles: np.ndarray, target: np.ndarray, budget: float, tie: np.ndarray) -> float:
    order = np.lexsort((tie, -score))
    cum = np.cumsum(miles[order])
    take = order[cum <= budget * miles.sum() + 1e-12]
    return target[take].sum() / target.sum()


def main():
    f = pd.read_pickle(TAB / "segment_year.pkl")
    seg = segment_frame(f)
    mu_ka, a_ka, note_ka = spf(seg, "ka_train")
    mu_all, a_all, note_all = spf(seg, "crashes_train")
    seg["mu_ka"], seg["mu_all"] = mu_ka, mu_all
    w_ka, w_all = 1 / (1 + a_ka * seg.mu_ka), 1 / (1 + a_all * seg.mu_all)
    seg["eb_ka"] = w_ka * seg.mu_ka + (1 - w_ka) * seg.ka_train
    seg["eb_all"] = w_all * seg.mu_all + (1 - w_all) * seg.crashes_train
    log(f"SPFs fitted: K/A alpha={a_ka:.3f} ({note_ka}); all-crash alpha={a_all:.3f} ({note_all})")

    cand = seg[seg.flag.between(1, 5)].reset_index(drop=True)
    cand["corridor"] = cand.groupby(["pr", "lane_vol", "flag"]).ngroup()   # one screen line per key
    rng = np.random.default_rng(6000)
    miles = cand.miles.to_numpy()
    flag = cand.flag.to_numpy()
    # Screen order: category 1 ("best potential") first. Within a category the screen gives no order, so the
    # primary version orders segments at random (averaged over draws); a variant breaks ties by lower volume.
    scores = {
        "screen order (random within category)": -flag.astype(float),
        "screen order, lowest volume first": -(flag * 1e6 + cand.lane_vol.to_numpy()),
        "lane volume (busiest first)": cand.lane_vol.to_numpy(),
        "K/A history 2016-20": cand.ka_train.to_numpy() / miles,
        "SPF prediction": cand.mu_ka.to_numpy() / miles,
        "Empirical Bayes, K/A": cand.eb_ka.to_numpy() / miles,
        "Empirical Bayes, all crashes": cand.eb_all.to_numpy() / miles,
        "EB excess, all crashes": (cand.eb_all - cand.mu_all).to_numpy() / miles,
    }
    TIE_DRAWS = 200
    TIED = {"screen order (random within category)", "screen order, lowest volume first",
             "lane volume (busiest first)", "K/A history 2016-20"}     # rankings with many tied scores
    routes = pd.factorize(cand.pr)[0]
    groups = [np.flatnonzero(routes == r) for r in range(routes.max() + 1)]

    def cap_mean(score, idx, target, b, draws):
        return float(np.mean([capture(score[idx], miles[idx], target[idx], b, rng.random(len(idx))) for _ in range(draws)]))

    rows, diffs = [], []
    for scope, mask in [("Seven counties", np.ones(len(cand), bool)), ("Detroit", cand.either_detroit.eq(1).to_numpy())]:
        idx = np.flatnonzero(mask)
        scope_groups = [g[mask[g]] for g in groups if mask[g].any()]
        boots = [np.concatenate([scope_groups[i] for i in rng.integers(0, len(scope_groups), len(scope_groups))])
                 for _ in range(B)]
        for target_name in ["ka_test", "crashes_test"]:
            target = cand[target_name].to_numpy()
            for name, score in scores.items():
                draws = TIE_DRAWS if name in TIED else 1
                for b in BUDGETS:
                    point = cap_mean(score, idx, target, b, draws)
                    boot = [capture(score[pk], miles[pk], target[pk], b, rng.random(len(pk))) for pk in boots] \
                        if b in (0.10, 0.20) else []
                    lo, hi = (np.percentile(boot, [2.5, 97.5]) if boot else (np.nan, np.nan))
                    rows.append(dict(scope=scope, target=target_name, ranking=name, budget_share_of_miles=b,
                                     captured_share=point, lo=lo, hi=hi, candidates=len(idx),
                                     candidate_miles=miles[idx].sum(), target_total=int(target[idx].sum())))
            if target_name == "ka_test":                                 # paired differences, same resamples
                for other, contrast in [("screen order (random within category)", "EB all crashes minus screen order"),
                                        ("Empirical Bayes, K/A", "EB all crashes minus EB K/A")]:
                    for b in (0.10, 0.20):
                        d = [capture(scores["Empirical Bayes, all crashes"][pk], miles[pk], target[pk], b, rng.random(len(pk)))
                             - capture(scores[other][pk], miles[pk], target[pk], b, rng.random(len(pk))) for pk in boots]
                        point = cap_mean(scores["Empirical Bayes, all crashes"], idx, target, b, 1) \
                            - cap_mean(scores[other], idx, target, b, TIE_DRAWS if other in TIED else 1)
                        diffs.append(dict(scope=scope, budget_share_of_miles=b, contrast=contrast, diff=point,
                                          boot_mean=float(np.mean(d)), lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5)))
            log(f"{scope} / {target_name}: rankings scored")
    out = pd.DataFrame(rows)
    out.to_csv(TAB / "14_screen_validation.csv", index=False, float_format="%.5g")
    pd.DataFrame(diffs).to_csv(TAB / "14_screen_paired_difference.csv", index=False, float_format="%.5g")

    # Corridor level: aggregate segments of one screen line (route, modeled volume, category) and rank corridors.
    corr = cand.groupby("corridor").agg(miles=("miles", "sum"), flag=("flag", "first"), lane_vol=("lane_vol", "first"),
                                        eb_all=("eb_all", "sum"), ka_test=("ka_test", "sum"),
                                        detroit=("either_detroit", "max")).reset_index()
    crow = []
    cm = corr.miles.to_numpy()
    for scope, cmask in [("Seven counties", np.ones(len(corr), bool)), ("Detroit", corr.detroit.eq(1).to_numpy())]:
        ci_ = np.flatnonzero(cmask)
        for name, score in [("screen order (random within category)", -corr.flag.to_numpy().astype(float)),
                            ("Empirical Bayes, all crashes", corr.eb_all.to_numpy() / cm)]:
            draws = TIE_DRAWS if name.startswith("screen") else 1
            for b in BUDGETS:
                v = np.mean([capture(score[ci_], cm[ci_], corr.ka_test.to_numpy()[ci_], b, rng.random(len(ci_)))
                             for _ in range(draws)])
                crow.append(dict(scope=scope, level="corridor", ranking=name, budget_share_of_miles=b, captured_share=v,
                                 corridors=len(ci_)))
    pd.DataFrame(crow).to_csv(TAB / "14_screen_corridor_level.csv", index=False, float_format="%.5g")

    curves = []
    for scope, mask in [("Seven counties", np.ones(len(cand), bool)), ("Detroit", cand.either_detroit.eq(1).to_numpy())]:
        idx = np.flatnonzero(mask)
        target = cand.ka_test.to_numpy()
        grid = np.round(np.arange(0.0, 1.0001, 0.01), 2)
        for name, score in scores.items():
            draws = TIE_DRAWS if name in TIED else 1
            cv = np.mean([capture_curve(score[idx], miles[idx], target[idx].astype(float), grid, rng.random(len(idx)))
                          for _ in range(draws)], axis=0)
            for b, v in zip(grid, cv):
                curves.append(dict(scope=scope, ranking=name, budget_share_of_miles=b, captured_share=v if b > 0 else 0.0))
    pd.DataFrame(curves).to_csv(TAB / "14_screen_capture_curves.csv", index=False, float_format="%.5g")

    # Burden by screen category in both periods (training rates rule out a post-2020 treatment explanation).
    prof = cand.groupby("flag").agg(segments=("seg_id", "size"), miles=("miles", "sum"), ka_train=("ka_train", "sum"),
                                    ka_test=("ka_test", "sum"), crashes_test=("crashes_test", "sum"),
                                    median_lane_vol=("lane_vol", "median"))
    prof["ka_train_per_100_mile_years"] = 100 * prof.ka_train / (prof.miles * 5)
    prof["ka_test_per_100_mile_years"] = 100 * prof.ka_test / (prof.miles * 5)
    prof.to_csv(TAB / "14_screen_category_profile.csv", float_format="%.5g")
    shares = []
    for scope, m in [("Seven counties", np.ones(len(cand), bool)), ("Detroit", cand.either_detroit.eq(1).to_numpy())]:
        mi = cand[m].groupby("flag").miles.sum()
        shares += [dict(scope=scope, flag=k, share_of_miles=v / mi.sum()) for k, v in mi.items()]
    pd.DataFrame(shares).to_csv(TAB / "14_category_mile_share.csv", index=False, float_format="%.5g")

    # Feasibility x need: which screen categories make up EB's top 20% of candidate miles (seven counties)?
    order = np.lexsort((rng.random(len(cand)), -scores["Empirical Bayes, all crashes"]))
    top = order[np.cumsum(miles[order]) <= 0.20 * miles.sum()]
    fx = cand.iloc[top].groupby("flag").miles.sum() / miles[top].sum()
    fx.rename("share_of_EB_top20_miles").to_csv(TAB / "14_feasibility_by_need.csv", float_format="%.5g")

    pd.set_option("display.width", 200)
    show = out[out.target.eq("ka_test") & out.budget_share_of_miles.isin([0.1, 0.2])]
    print(show[["scope", "ranking", "budget_share_of_miles", "captured_share", "lo", "hi"]].round(3).to_string(index=False))
    print(pd.DataFrame(diffs).round(3).to_string(index=False))
    print(pd.DataFrame(crow).query("budget_share_of_miles in [0.1, 0.2]").round(3).to_string(index=False))
    print(prof.round(2).to_string()); print(fx.round(3).to_string())


if __name__ == "__main__":
    main()

"""Severity models: darkness, deer, night-gap decomposition, and what is knowable when.

Stages:
  darkness   same-clock-hour design: hours that are dark in some seasons and light in others; compare
             dark vs light (solar elevation) with hour, month, year (+ county) fixed effects and a weekend
             indicator;
             overall, pedestrian, non-pedestrian; street-lit vs unlit for pedestrians in the dark.
  deer       adjusted model without / with a deer indicator / with deer x darkness (omitted variable).
  khb        KHB decomposition of the night (22-05) vs midday (10-14) K/A gap, whole-day bootstrap;
             region controls for deer (crash-type coding files 97% of deer strikes as single-vehicle).
  predict    three availability tiers x temporal vs random split; recalibration; top-k capture.

Usage: python analysis/severity.py darkness|deer|khb [--boot 200]|predict
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "outputs" / "tables"
SEED = 6000
t0 = time.time()
REF = {"tod": "0_Midday(10-14)", "light": "day", "surf": "dry", "spd": "30_35", "ctype": "angle",
       "sun": "light", "county": "Wayne"}
NIGHT = "tod_4_Night(22-5)"


def log(msg):
    print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)


def load() -> pd.DataFrame:
    c = pd.read_pickle(TAB / "crash_level.pkl")
    return c[c.valid_hour].reset_index(drop=True)


def scopes(c):
    yield "Detroit", c[c.detroit.eq(1)]
    yield "Seven counties", c


def dummies(d, col):
    if col not in REF:
        return d[[col]].astype(float)
    x = pd.get_dummies(d[col].astype(str), prefix=col, dtype=float)
    return x.drop(columns=f"{col}_{REF[col]}")


def fe(d, cols):
    return pd.concat([pd.get_dummies(d[c].astype(str), prefix=c, drop_first=True, dtype=float) for c in cols], axis=1)


DROPPED: list[str] = []          # separated fixed-effect levels, reported in the output tables


def logit(y, X, groups=None):
    """Logit with optional cluster SEs. Fixed-effect indicators whose level has no K/A (or only K/A)
    are not identified (complete separation) and are dropped; those crashes stay in the model and are
    absorbed by the reference level. A Newton fit that fails its step test is accepted only if the
    score is numerically zero and L-BFGS followed by Newton reaches the same solution."""
    X = X.loc[:, X.std().gt(0).to_numpy() | (X.columns == "const")]
    binary = [c for c in X if c != "const" and X[c].isin([0, 1]).all()]
    sep = [c for c in binary if y[X[c].to_numpy() == 1].sum() in (0, X[c].sum())]
    X = X.drop(columns=sep)
    DROPPED.extend(sep)
    m = sm.Logit(y, X)
    kw = {} if groups is None else dict(cov_type="cluster", cov_kwds={"groups": groups})
    res = m.fit(disp=0, method="newton", maxiter=200, **kw)
    if not res.mle_retvals["converged"]:
        alt = m.fit(disp=0, method="newton", maxiter=200, start_params=m.fit(disp=0, method="lbfgs", maxiter=5000).params)
        grad = np.abs(m.score(res.params.to_numpy())).max()
        if not (abs(alt.llf - res.llf) < 1e-2 and np.allclose(alt.params, res.params, atol=1e-3) and grad < 1e-2):
            raise RuntimeError(f"logit did not converge (max |score| {grad:.2e})")
    return res


def ci_row(res, term, **extra):
    ci = res.conf_int().loc[term]
    return dict(**extra, term=term, OR=np.exp(res.params[term]), lo=np.exp(ci[0]), hi=np.exp(ci[1]),
                p=res.pvalues[term])


# ---------------------------------------------------------------------------------------------
# RQ3: darkness at the same clock hour
# ---------------------------------------------------------------------------------------------
def darkness():
    c = load()
    rows = []
    for scope, d in scopes(c):
        d = d[d.DEER.eq(0) & d.sun.isin(["dark", "light"])]
        share = d.groupby("HOUR").sun.apply(lambda s: s.eq("dark").mean())
        hours = share[(share > 0.05) & (share < 0.95)].index.tolist()
        s = d[d.HOUR.isin(hours)].assign(dark=lambda x: x.sun.eq("dark").astype(float))
        cols = ["HOUR", "month", "YEAR"] + (["county"] if scope != "Detroit" else [])
        for group, g in [("all crashes", s), ("pedestrian", s[s.PEDESTRIAN.eq(1)]),
                         ("non-pedestrian", s[s.PEDESTRIAN.eq(0)])]:
            X = sm.add_constant(pd.concat([g[["dark", "weekend"]].astype(float), fe(g, cols)], axis=1))
            res = logit(g.ka.to_numpy(), X, g.day_id.to_numpy())
            rd = res.get_margeff(at="overall", dummy=True).summary_frame().loc["dark"]
            rows.append(ci_row(res, "dark", scope=scope, group=group, design="same clock hour, dark vs light",
                               rd_pp=100 * rd["dy/dx"], rd_lo=100 * rd["Conf. Int. Low"], rd_hi=100 * rd["Cont. Int. Hi."],
                               hours="|".join(map(str, hours)), n=len(g), ka=int(g.ka.sum()),
                               ka_pct_light=100 * g.ka[g.dark.eq(0)].mean(), ka_pct_dark=100 * g.ka[g.dark.eq(1)].mean()))
        # Interaction test: does darkness matter more for pedestrians?
        X = sm.add_constant(pd.concat([s[["dark", "weekend", "PEDESTRIAN"]].astype(float),
                                       (s.dark * s.PEDESTRIAN).rename("dark_x_ped"), fe(s, cols)], axis=1))
        res = logit(s.ka.to_numpy(), X, s.day_id.to_numpy())
        rows.append(ci_row(res, "dark_x_ped", scope=scope, group="interaction dark x pedestrian",
                           design="ratio of ORs", hours="|".join(map(str, hours)), n=len(s), ka=int(s.ka.sum())))
        # Street lighting for pedestrians in the dark (officer code), same hours and all night hours.
        p = d[d.PEDESTRIAN.eq(1) & d.light.isin(["dark_lit", "dark_unlit"])]
        p = p.assign(unlit=p.light.eq("dark_unlit").astype(float))
        lcols = ["HOUR", "month", "YEAR", "spd"] + (["county"] if scope != "Detroit" else [])
        X = sm.add_constant(pd.concat([p[["unlit", "weekend"]].astype(float), fe(p, lcols)], axis=1))
        res = logit(p.ka.to_numpy(), X, p.day_id.to_numpy())
        rows.append(ci_row(res, "unlit", scope=scope, group="pedestrian, dark: unlit vs lighted",
                           design="officer lighting code; hour, month, year, posted speed (+county) FE", hours="all dark",
                           n=len(p), ka=int(p.ka.sum()),
                           ka_pct_light=100 * p.ka[p.unlit.eq(0)].mean(), ka_pct_dark=100 * p.ka[p.unlit.eq(1)].mean()))
        log(f"{scope}: darkness designs done")
    pd.DataFrame(rows).to_csv(TAB / "20_darkness_same_hour.csv", index=False, float_format="%.5g")
    pd.Series(sorted(set(DROPPED)), name="separated_level_dropped").to_csv(TAB / "20_darkness_dropped_levels.csv",
                                                                           index=False)


# ---------------------------------------------------------------------------------------------
# Main adjusted design (shared by deer and KHB)
# ---------------------------------------------------------------------------------------------
BLOCKS = {
    "Darkness (lighting code)": ["light"],
    "Impairment (alcohol, drugs)": ["ALCOHOL", "DRUG"],
    "Vulnerable road users": ["PEDESTRIAN", "BICYCLE", "MOTORCYCLE"],
    "Crash type": ["ctype"],
    "Road (speed limit, surface)": ["spd", "surf"],
    "Hit-and-run (reporting)": ["HITNRUN"],
}


def design(d, blocks, county: bool, deer: bool):
    T = dummies(d, "tod")
    controls = [d[["weekend"]].astype(float), pd.get_dummies(d.YEAR, prefix="y", drop_first=True, dtype=float)]
    if county:
        controls.append(dummies(d, "county"))
    if deer:
        controls.append(d[["DEER"]].astype(float))
    C = pd.concat(controls, axis=1)
    Z = {b: pd.concat([dummies(d, col) for col in cols], axis=1) for b, cols in blocks.items()}
    return T, C, Z


def deer():
    c = load()
    rows = []
    for scope, d in scopes(c):
        county = scope != "Detroit"
        T, C, Z = design(d, BLOCKS, county, deer=False)
        base = pd.concat([T, C, pd.concat(Z.values(), axis=1)], axis=1)
        specs = {"A: no deer term": base, "B: + deer indicator": base.assign(DEER=d.DEER.astype(float)),
                 "C: + deer x darkness": base.assign(DEER=d.DEER.astype(float),
                                                     dark_unlit_x_deer=base.light_dark_unlit * d.DEER,
                                                     dark_lit_x_deer=base.light_dark_lit * d.DEER)}
        for name, X in specs.items():
            if scope == "Detroit" and name != "A: no deer term":
                continue                                            # 127 Detroit deer crashes, none K/A
            res = logit(d.ka.to_numpy(), sm.add_constant(X), d.day_id.to_numpy())
            for term in ["light_dark_unlit", "light_dark_lit", "light_dawn_dusk", NIGHT, "DEER", "dark_unlit_x_deer"]:
                if term in res.params:
                    rows.append(ci_row(res, term, scope=scope, model=name))
        rows.append(dict(scope=scope, model="context", term="deer crashes", OR=np.nan,
                         n=int(d.DEER.sum()), ka=int(d.ka[d.DEER.eq(1)].sum()),
                         share_single_vehicle=float(d.ctype[d.DEER.eq(1)].eq("single").mean()),
                         share_of_dark_unlit=float(d.DEER[d.light.eq("dark_unlit")].mean())))
        log(f"{scope}: deer specifications done")
    pd.DataFrame(rows).to_csv(TAB / "21_deer_omitted_variable.csv", index=False, float_format="%.5g")


# ---------------------------------------------------------------------------------------------
# Night gap: KHB decomposition with whole-day bootstrap
# ---------------------------------------------------------------------------------------------
def fit_plain(y, X):
    """Unclustered logit used inside KHB and its bootstrap. Raises if the optimum is not verified."""
    m = sm.Logit(y, X)
    res = m.fit(disp=0, method="newton", maxiter=100)
    if res.mle_retvals["converged"] and np.isfinite(res.params).all():
        return res
    alt = m.fit(disp=0, method="newton", maxiter=100, start_params=m.fit(disp=0, method="lbfgs", maxiter=5000).params)
    grad = np.abs(m.score(np.asarray(res.params))).max()
    if not (abs(alt.llf - res.llf) < 1e-2 and np.allclose(alt.params, res.params, atol=1e-3) and grad < 1e-2):
        raise RuntimeError(f"KHB logit did not converge (max |score| {grad:.2e})")
    return res


def drop_separated(df: pd.DataFrame, y: np.ndarray) -> tuple[pd.DataFrame, list[str]]:
    """Drop binary columns whose level has no events or only events (complete separation)."""
    sep = [c for c in df if df[c].isin([0, 1]).all() and y[df[c].to_numpy() == 1].sum() in (0, df[c].sum())]
    return df.drop(columns=sep), sep


def khb_point(d, blocks, county, deer):
    T, C, Z = design(d, blocks, county, deer)
    y = d.ka.to_numpy()
    C, sep_c = drop_separated(C.loc[:, C.std().gt(0).to_numpy()], y)
    Z = {b: drop_separated(z.loc[:, z.std().gt(0).to_numpy()], y)[0] for b, z in Z.items()}
    sep_z = [c for b, z in design(d, blocks, county, deer)[2].items() for c in z if c not in Z[b]]
    TC = np.column_stack([np.ones(len(d)), T, C])
    Zall = pd.concat(Z.values(), axis=1)
    coef, *_ = np.linalg.lstsq(TC, Zall.to_numpy(), rcond=None)
    i = 1 + list(T.columns).index(NIGHT)
    tau = pd.Series(coef[i], index=Zall.columns)
    Zres = Zall.to_numpy() - TC @ coef
    full = fit_plain(y, np.column_stack([TC, Zall]))
    red = fit_plain(y, np.column_stack([TC, Zres]))
    beta = pd.Series(full.params[TC.shape[1]:], index=Zall.columns)
    out = {"total": red.params[i], "direct": full.params[i], "_dropped": "|".join(sep_c + sep_z) or "none"}
    for b, z in Z.items():
        out[b] = float((tau[z.columns] * beta[z.columns]).sum())
    others = [1 + k for k, col in enumerate(T.columns) if col != NIGHT]

    def ame(m, X):
        X1, X0 = X.copy(), X.copy()
        X1[:, i], X0[:, i] = 1, 0
        X1[:, others], X0[:, others] = 0, 0
        return 100 * (m.predict(X1) - m.predict(X0)).mean()

    out["AME_total"] = ame(fit_plain(y, TC), TC)
    out["AME_direct"] = ame(full, np.column_stack([TC, Zall]))
    return out


def khb(B: int):
    c = load()
    rng = np.random.default_rng(SEED)
    tables = []
    for scope, d in scopes(c):
        county, deer_ctrl = scope != "Detroit", scope != "Detroit"
        point = khb_point(d, BLOCKS, county, deer_ctrl)
        days = d.day_id.to_numpy()
        uniq, inv = np.unique(days, return_inverse=True)
        order, counts = np.argsort(inv, kind="stable"), np.bincount(inv)
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        reps, failed = [], 0
        for r in range(B):
            pick = rng.integers(0, len(uniq), len(uniq))
            idx = np.concatenate([order[starts[g]:starts[g] + counts[g]] for g in pick])
            try:
                reps.append(khb_point(d.iloc[idx], BLOCKS, county, deer_ctrl))
            except RuntimeError:
                failed += 1
            if (r + 1) % 25 == 0:
                log(f"  {scope} bootstrap {r + 1}/{B}")
        reps = pd.DataFrame(reps).drop(columns="_dropped")
        reps.to_csv(TAB / f"22_khb_bootstrap_{scope.replace(' ', '_')}.csv", index=False)
        tables.append(dict(scope=scope, analysis="main", quantity="bootstrap replicates used", estimate=len(reps),
                           note=f"failed={failed}; dropped separated levels={point['_dropped']}"))
        for k, v in point.items():
            if k == "_dropped":
                continue
            row = dict(scope=scope, analysis="main", quantity=k, estimate=v)
            if k in ("total", "direct"):
                row["OR"] = np.exp(v)
                s = reps[k]
            elif k.startswith("AME"):
                s = reps[k]
            else:
                row["pct_of_total"] = 100 * v / point["total"]
                s = 100 * reps[k] / reps.total
            row["lo"], row["hi"] = np.percentile(s, [2.5, 97.5])
            tables.append(row)
        for key, num, den in [("explained (total - direct)", "direct", "total"), ("AME explained", "AME_direct", "AME_total")]:
            tables.append(dict(scope=scope, analysis="main", quantity=key, estimate=point[den] - point[num],
                               pct_of_total=100 * (1 - point[num] / point[den]),
                               lo=np.percentile(100 * (1 - reps[num] / reps[den]), 2.5),
                               hi=np.percentile(100 * (1 - reps[num] / reps[den]), 97.5)))
        # Sensitivity (point estimates): K-only outcome, excluding hit-and-run, excluding 2020-21, sun darkness.
        sens = {"fatal only (K)": d.assign(ka=d.k), "excl. hit-and-run": d[d.HITNRUN.eq(0)],
                "excl. 2020-2021": d[~d.YEAR.isin([2020, 2021])]}
        for label, dd in sens.items():
            bl = {k: v for k, v in BLOCKS.items() if not (label == "excl. hit-and-run" and k.startswith("Hit"))}
            p = khb_point(dd, bl, county, deer_ctrl)
            tables.append(dict(scope=scope, analysis=label, quantity="dropped separated levels", estimate=np.nan,
                               note=p["_dropped"]))
            tables.append(dict(scope=scope, analysis=label, quantity="explained (total - direct)",
                               estimate=p["total"] - p["direct"], pct_of_total=100 * (1 - p["direct"] / p["total"])))
            tables.append(dict(scope=scope, analysis=label, quantity="Darkness (lighting code)",
                               estimate=p["Darkness (lighting code)"],
                               pct_of_total=100 * p["Darkness (lighting code)"] / p["total"]))
            tables.append(dict(scope=scope, analysis=label, quantity="total", estimate=p["total"], OR=np.exp(p["total"])))
            tables.append(dict(scope=scope, analysis=label, quantity="AME explained", estimate=p["AME_total"] - p["AME_direct"],
                               pct_of_total=100 * (1 - p["AME_direct"] / p["AME_total"])))
        log(f"{scope}: KHB done")
    pd.DataFrame(tables).to_csv(TAB / "22_khb_night_gap.csv", index=False, float_format="%.5g")


# ---------------------------------------------------------------------------------------------
# What is knowable when
# ---------------------------------------------------------------------------------------------
TIERS = {
    "T0 ex-ante (road, time, calendar)": dict(num=["HOUR", "weekend", "month", "sun_elev", "ROADLANES"],
                                             cat=["spd", "county", "detroit", "road_nfc", "road_legalsystem"]),
    "T1 at notification (+ conditions, crash type, road users, hit-and-run, driver age)": dict(
        num=["INTR_INVL_IND", "PEDESTRIAN", "BICYCLE", "MOTORCYCLE", "DEER", "HITNRUN", "YOUNG", "ELDERLY"],
        cat=["light", "wx", "surf", "ctype"]),
    "T2 after investigation (+ recorded behaviour)": dict(
        num=["ALCOHOL", "DRUG", "SPEEDING", "DISTRACTED", "UNBELTED"], cat=[]),
}


def tier_matrix(c, upto: int) -> pd.DataFrame:
    num, cat = [], []
    for k, spec in enumerate(TIERS.values()):
        if k <= upto:
            num += spec["num"]
            cat += spec["cat"]
    X = pd.concat([c[num].astype(float).fillna(-1),
                   pd.get_dummies(c[cat].astype(str), columns=cat, dtype=float)], axis=1)
    return X


def predict():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    c = load()
    y = c.ka.to_numpy()
    tie = np.random.default_rng(SEED).random(len(c))
    temporal_train = c.YEAR.le(2023).to_numpy()
    idx = np.arange(len(c))
    rtr, rte = train_test_split(idx, test_size=0.2, random_state=SEED, stratify=y)
    random_train = np.zeros(len(c), bool)
    random_train[rtr] = True

    def evaluate(p, mask, **meta):
        yt, pt = y[mask], p[mask]
        out = dict(**meta, test_n=int(mask.sum()), test_ka=int(yt.sum()), base_rate=yt.mean(),
                   ROC_AUC=roc_auc_score(yt, pt), PR_AUC=average_precision_score(yt, pt), Brier=brier_score_loss(yt, pt),
                   mean_pred=pt.mean())
        order = np.lexsort((tie[mask], -pt))
        for b in (0.01, 0.05, 0.10):
            out[f"capture_top{int(b * 100)}pct"] = yt[order[: int(np.ceil(b * len(pt)))]].sum() / yt.sum()
        return out

    rows = []
    for t, tier in enumerate(TIERS):
        X = tier_matrix(c, t)
        for split, train in [("temporal 2016-23 -> 2024-25", temporal_train), ("random 80/20", random_train)]:
            test = ~train
            for name, model in [("logistic", make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))),
                                ("gradient boosting", HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                                                     random_state=0))]:
                model.fit(X[train], y[train])
                p = model.predict_proba(X)[:, 1]
                for scope, smask in [("Seven counties", np.ones(len(c), bool)), ("Detroit", c.detroit.eq(1).to_numpy())]:
                    rows.append(evaluate(p, test & smask, tier=tier, split=split, model=name, scope=scope,
                                         recalibrated=False))
                if split.startswith("temporal"):
                    # Intercept recalibration on the most recent training year (2023): shift log-odds so the
                    # mean prediction matches 2023's observed K/A rate, then evaluate on 2024-25.
                    from scipy.optimize import brentq
                    lo = np.log(p / (1 - p))
                    for scope, smask in [("Seven counties", np.ones(len(c), bool)), ("Detroit", c.detroit.eq(1).to_numpy())]:
                        # Intercept update to the scope's own most recent training year (2023).
                        recent = c.YEAR.eq(2023).to_numpy() & smask
                        shift = brentq(lambda s_: (1 / (1 + np.exp(-(lo[recent] + s_)))).mean() - y[recent].mean(), -3, 3)
                        pr = 1 / (1 + np.exp(-(lo + shift)))
                        rows.append(evaluate(pr, test & smask, tier=tier, split=split, model=name, scope=scope,
                                             recalibrated=True))
            log(f"{tier} / {split}: done")
    pd.DataFrame(rows).to_csv(TAB / "23_availability_tiers.csv", index=False, float_format="%.5g")
    fields = [dict(tier=t, field=f) for t, spec in TIERS.items() for f in spec["num"] + spec["cat"]]
    pd.DataFrame(fields).to_csv(TAB / "23_tier_fields.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["darkness", "deer", "khb", "predict"])
    ap.add_argument("--boot", type=int, default=200)
    a = ap.parse_args()
    {"darkness": darkness, "deer": deer, "predict": predict}.get(a.stage, lambda: khb(a.boot))()
    log(f"{a.stage} finished")


if __name__ == "__main__":
    main()

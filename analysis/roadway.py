"""Crash frequency and severity on road-diet-screened corridors.

Corridor frame: 2022 reference segments linked to exactly one SEMCOG excess-capacity model line
(>= 80% of length within 15 m), excluding freeways/expressways (NFC 1-2) and ramps, which the
SEMCOG screen does not evaluate, and model lines with zero modeled volume (meaning unresolved).

1.   Negative binomial (NB2) models of segment-year crash counts and fatal/serious (K/A) counts,
     offset log(segment miles), route-clustered standard errors.
2.   Crash-level logistic models of K/A given a crash on the corridor frame, with and without posted
     speed, to see how much of an excess-capacity severity gradient runs through posted speed.

Associations only: modeled lane volume is an undated scenario value used as a demand proxy.
Usage: python analysis/roadway.py
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "outputs" / "tables"
t0 = time.time()

LEGAL = {1: "state trunkline", 2: "county primary", 3: "county local", 4: "city major", 5: "city minor"}
NFC = {3: "principal arterial", 4: "minor arterial", 5: "major collector"}
LV_BINS = [0, 2500, 3750, 4500, 5000, 6000, 10000, np.inf]
LV_LABELS = ["<2.5k", "2.5-3.75k", "3.75-4.5k", "4.5-5k", "5-6k", "6-10k", ">10k"]


def log(msg):
    print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)


def road_covariates(d: pd.DataFrame, pav_col: str) -> pd.DataFrame:
    out = pd.DataFrame(index=d.index)
    out["log_lv"] = np.log(d.lane_vol / 3000.0)                      # centred at 3,000 veh/lane/day
    out["eligible"] = d.flag.between(1, 5).astype(float)            # on SEMCOG road-diet screen
    out["eligible_x_log_lv"] = out.eligible * out.log_lv
    out = out.join(pd.get_dummies(d.nfc.map(NFC).fillna("other class"), prefix="nfc", dtype=float)
                   .drop(columns="nfc_minor arterial"))
    out = out.join(pd.get_dummies(d.legalsystem.map(LEGAL).fillna("other"), prefix="juris", dtype=float)
                   .drop(columns="juris_county primary"))
    out["directional"] = d.trafalign.isin(["+", "-"]).astype(float)
    band = pd.cut(d[pav_col], [0, 4, 7, 10], labels=["poor 1-4", "fair 5-7", "good 8-10"]).astype(object)
    out = out.join(pd.get_dummies(band.fillna("unrated"), prefix="pav", dtype=float).drop(columns="pav_good 8-10"))
    return out


COUNTY = {163: "Wayne", 125: "Oakland", 99: "Macomb", 161: "Washtenaw", 93: "Livingston", 147: "St. Clair",
          115: "Monroe"}                                                # Michigan county FIPS (SEMCOG region)


def semcog_county(codes: pd.Series) -> pd.Series:
    """Map left-side county FIPS to names; boundary segments in adjacent counties become 'other'."""
    return codes.map(COUNTY).fillna("other")


def corridor_segments(f: pd.DataFrame) -> pd.DataFrame:
    keep = f.capacity_candidates.eq(1) & ~f.nfc.isin([1, 2]) & f.ramp.ne(1) & f.lane_vol.gt(0)
    return f[keep].copy()


def fit_nb(y, X, offset, groups):
    """NB2 with offset. Start from a Poisson GLM, optimise with BFGS, polish with Newton.

    A fit is accepted only if it converged and every parameter and the log-likelihood are finite.
    """
    Xc = sm.add_constant(X)
    rank = np.linalg.matrix_rank(Xc.to_numpy())
    if rank < Xc.shape[1]:
        raise ValueError(f"design matrix is rank deficient ({rank} < {Xc.shape[1]})")
    pois = sm.GLM(y, Xc, family=sm.families.Poisson(), offset=offset).fit()
    start = np.append(pois.params.to_numpy(), 1.0)                  # alpha start
    model = sm.NegativeBinomial(y, Xc, offset=offset, loglike_method="nb2")
    res = model.fit(disp=0, method="newton", maxiter=100, start_params=start,
                    cov_type="cluster", cov_kwds={"groups": groups})
    res.convergence_note = "newton"
    if not bool(res.mle_retvals.get("converged", False)):
        # Sparse outcomes give a flat likelihood where Newton's step test can fail at the optimum.
        # Accept only if an independent optimiser (L-BFGS, then Newton) reaches the same solution.
        alt0 = model.fit(disp=0, method="lbfgs", maxiter=5000, start_params=start)
        alt = model.fit(disp=0, method="newton", maxiter=100, start_params=alt0.params)
        grad = np.abs(model.score(res.params.to_numpy())).max()
        same = abs(alt.llf - res.llf) < 1e-2 and np.allclose(alt.params, res.params, atol=1e-3)
        if not (same and grad < 1e-2):
            raise RuntimeError(f"NB fit did not converge (optimisers agree={same}, max |score|={grad:.2e})")
        res.convergence_note = f"two optimisers agree; max |score| {grad:.1e} (Newton step test not met)"
    if not (np.isfinite(res.params).all() and np.isfinite(res.llf) and np.isfinite(res.bse).all()):
        raise RuntimeError("NB fit has non-finite estimates")
    return res


def fit_logit_checked(y, X, groups):
    """Logit with route-clustered SEs. Accept a fit whose Newton step test fails only if the score is
    numerically zero and an independent optimiser (L-BFGS then Newton) reaches the same solution."""
    model = sm.Logit(y, X)
    res = model.fit(disp=0, method="newton", maxiter=200, cov_type="cluster", cov_kwds={"groups": groups})
    if bool(res.mle_retvals["converged"]):
        return res, "newton"
    alt0 = model.fit(disp=0, method="lbfgs", maxiter=5000)
    alt = model.fit(disp=0, method="newton", maxiter=200, start_params=alt0.params)
    grad = np.abs(model.score(res.params.to_numpy())).max()
    if not (abs(alt.llf - res.llf) < 1e-2 and np.allclose(alt.params, res.params, atol=1e-3) and grad < 1e-2):
        raise RuntimeError(f"logit did not converge (max |score| {grad:.2e})")
    return res, f"two optimisers agree; max |score| {grad:.1e}"


def screened_slope(res, scope, model, ratio):
    """Lane-volume slope on screened segments: beta(log_lv) + beta(eligible_x_log_lv), with its own SE."""
    w = pd.Series(0.0, index=res.params.index)
    w["log_lv"], w["eligible_x_log_lv"] = 1.0, 1.0
    est = float(w @ res.params)
    se = float(np.sqrt(w @ res.cov_params() @ w))
    return dict(scope=scope, model=model, term="log_lv (screened = log_lv + eligible_x_log_lv)", estimate=est,
                **{ratio: np.exp(est)}, lo=np.exp(est - 1.96 * se), hi=np.exp(est + 1.96 * se), p=np.nan,
                se=se, est_lo=est - 1.96 * se, est_hi=est + 1.96 * se)


def table(res, model, scope, ratio="IRR"):
    ci = res.conf_int()
    rows = [screened_slope(res, scope, model, ratio)]
    for term in res.params.index:
        if term in ("const", "alpha") or term.startswith(("y_", "county_")):
            continue                                                # alpha is reported in the fit table
        rows.append(dict(scope=scope, model=model, term=term, estimate=res.params[term], **{ratio: np.exp(res.params[term])},
                         lo=np.exp(ci.loc[term, 0]), hi=np.exp(ci.loc[term, 1]), p=res.pvalues[term],
                         se=res.bse[term], est_lo=ci.loc[term, 0], est_hi=ci.loc[term, 1]))
    return rows


def frequency(f: pd.DataFrame):
    rows, fits = [], []
    for scope, d in [("Seven counties", f), ("Detroit", f[f.either_detroit.eq(1)])]:
        X = road_covariates(d, "pav_prev_seg")
        X = X.join(pd.get_dummies(d.YEAR, prefix="y", drop_first=True, dtype=float))
        if scope != "Detroit":
            X = X.join(pd.get_dummies(semcog_county(d.countyl), prefix="county", dtype=float).drop(columns="county_Wayne"))
            X["detroit"] = d.either_detroit.astype(float)
        offset = np.log(d.miles.to_numpy())
        groups = pd.factorize(d.pr)[0]
        for outcome in ["crashes", "ka"]:
            started = time.time()
            res = fit_nb(d[outcome].to_numpy(), X, offset, groups)
            rows += table(res, f"NB {outcome}", scope)
            fits.append(dict(scope=scope, model=f"NB {outcome}", segment_years=len(d), segments=d.seg_id.nunique(),
                             routes=int(d.pr.nunique()), events=int(d[outcome].sum()), alpha=res.params["alpha"],
                             llf=res.llf, convergence=res.convergence_note,
                             seconds=round(time.time() - started, 1)))
            log(f"{scope}: NB {outcome} fitted (elasticity of {outcome}/mile wrt lane volume, "
                f"non-screened = {res.params['log_lv']:.2f}; screened = "
                f"{res.params['log_lv'] + res.params['eligible_x_log_lv']:.2f})")
    return pd.DataFrame(rows), pd.DataFrame(fits)


def descriptive(f: pd.DataFrame, crashes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scope, d, c in [("Seven counties", f, crashes), ("Detroit", f[f.either_detroit.eq(1)],
                                                          crashes[crashes.seg_detroit.eq(1)])]:
        for elig, g in d.groupby(d.flag.between(1, 5)):
            cg = c[c.flag.between(1, 5).eq(elig)]
            for b, part in g.groupby(pd.cut(g.lane_vol, LV_BINS, labels=LV_LABELS), observed=True):
                cp = cg[pd.cut(cg.lane_vol, LV_BINS, labels=LV_LABELS) == b]
                mile_years = part.miles.sum()
                rows.append(dict(scope=scope, screened=bool(elig), lane_volume=str(b), segments=part.seg_id.nunique(),
                                 mile_years=mile_years, crashes=int(part.crashes.sum()), ka=int(part.ka.sum()),
                                 crashes_per_mile_year=part.crashes.sum() / mile_years,
                                 ka_per_100_mile_years=100 * part.ka.sum() / mile_years,
                                 ka_share_pct=100 * cp.ka.mean() if len(cp) else np.nan, crash_n=len(cp),
                                 pedestrian_share_pct=100 * cp.PEDESTRIAN.mean() if len(cp) else np.nan,
                                 posted_ge45_pct=100 * cp.spd.isin(["40_45", "ge50"]).mean() if len(cp) else np.nan))
    return pd.DataFrame(rows)


CRASH_BLOCKS = ["tod", "light", "ctype", "surf"]
CRASH_FLAGS = ["PEDESTRIAN", "BICYCLE", "MOTORCYCLE", "ALCOHOL", "DRUG", "HITNRUN", "DEER", "weekend"]
REF = {"tod": "0_Midday(10-14)", "light": "day", "ctype": "angle", "surf": "dry", "spd": "30_35"}


def crash_design(c: pd.DataFrame, with_speed: bool, region: bool, road_only: bool = False) -> pd.DataFrame:
    X = road_covariates(c, "pav_prev")
    if road_only:                     # total association: road context, year and place only (no crash mediators)
        X = X.join(pd.get_dummies(c.YEAR, prefix="y", drop_first=True, dtype=float))
        if region:
            X = X.join(pd.get_dummies(c.county.astype(str), prefix="county", drop_first=True, dtype=float))
            X["detroit"] = c.seg_detroit.astype(float)
        return X
    for col in CRASH_BLOCKS + (["spd"] if with_speed else []):
        X = X.join(pd.get_dummies(c[col].astype(str), prefix=col, dtype=float).drop(columns=f"{col}_{REF[col]}"))
    X = X.join(c[CRASH_FLAGS].astype(float))
    X = X.join(pd.get_dummies(c.YEAR, prefix="y", drop_first=True, dtype=float))
    if region:
        X = X.join(pd.get_dummies(c.county.astype(str), prefix="county", drop_first=True, dtype=float))
        X["detroit"] = c.seg_detroit.astype(float)
    return X


def severity(crashes: pd.DataFrame, corridor: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    road = corridor[corridor.YEAR.eq(2022)][["seg_id", "nfc", "legalsystem", "trafalign"]]
    c = crashes[crashes.valid_hour].merge(road, on="seg_id", how="inner", validate="many_to_one")
    rows, fits = [], []
    for scope, d in [("Seven counties", c), ("Detroit", c[c.seg_detroit.eq(1)])]:
        groups = pd.factorize(d.PR.fillna(-1))[0]
        for label, speed, road_only in [("K/A logit, road context only", False, True),
                                         ("K/A logit, no posted speed", False, False),
                                         ("K/A logit, + posted speed", True, False)]:
            X = sm.add_constant(crash_design(d, speed, scope != "Detroit", road_only))
            X = X.loc[:, X.std().gt(0).to_numpy() | (X.columns == "const")]   # drop levels absent here
            # Complete separation: an indicator whose level has no K/A (or only K/A) is not identified
            # (e.g., 65 Detroit corridor deer crashes, none K/A). Drop it and record the exclusion.
            binary = [c for c in X if c != "const" and X[c].isin([0, 1]).all()]
            sep = [c for c in binary if d.ka[X[c].eq(1)].sum() in (0, X[c].sum())]
            X = X.drop(columns=sep)
            res, note = fit_logit_checked(d.ka.to_numpy(), X, groups)
            rows += table(res, label, scope, ratio="OR")
            fits.append(dict(scope=scope, model=label, crashes=len(d), ka=int(d.ka.sum()), pseudo_r2=res.prsquared,
                             convergence=note, dropped_separated="|".join(sep) or "none"))
            log(f"{scope}: {label} (OR per log lane volume, non-screened {np.exp(res.params['log_lv']):.2f}; "
                f"screened {np.exp(res.params['log_lv'] + res.params['eligible_x_log_lv']):.2f})")
    return pd.DataFrame(rows), pd.DataFrame(fits)


def main():
    f = pd.read_pickle(TAB / "segment_year.pkl")
    crashes = pd.read_pickle(TAB / "crash_level.pkl")
    corridor = corridor_segments(f)
    acc = pd.DataFrame([
        dict(step="segments linked to exactly one screen line", segments=f[f.capacity_candidates.eq(1)].seg_id.nunique()),
        dict(step="excluded: freeway/expressway (NFC 1-2)", segments=f[f.capacity_candidates.eq(1) & f.nfc.isin([1, 2])].seg_id.nunique()),
        dict(step="excluded: ramp", segments=f[f.capacity_candidates.eq(1) & ~f.nfc.isin([1, 2]) & f.ramp.eq(1)].seg_id.nunique()),
        dict(step="excluded: zero modeled lane volume", segments=f[f.capacity_candidates.eq(1) & ~f.nfc.isin([1, 2]) & f.ramp.ne(1) & f.lane_vol.eq(0)].seg_id.nunique()),
        dict(step="corridor frame", segments=corridor.seg_id.nunique(), segment_years=len(corridor),
             miles=corridor[corridor.YEAR.eq(2022)].miles.sum(), crashes=int(corridor.crashes.sum()), ka=int(corridor.ka.sum())),
    ])
    acc.to_csv(TAB / "10_corridor_accounting.csv", index=False)
    log(f"corridor frame: {corridor.seg_id.nunique():,} segments, {int(corridor.crashes.sum()):,} crashes")
    descriptive(corridor, crashes[crashes.seg_id.isin(set(corridor.seg_id)) & crashes.valid_hour]) \
        .to_csv(TAB / "12_lane_volume_profile.csv", index=False, float_format="%.5g")
    nb, nb_fit = frequency(corridor)
    nb.to_csv(TAB / "11_nb_frequency.csv", index=False, float_format="%.5g")
    nb_fit.to_csv(TAB / "11_nb_fit.csv", index=False, float_format="%.5g")
    sev, sev_fit = severity(crashes, corridor)
    sev.to_csv(TAB / "13_corridor_severity.csv", index=False, float_format="%.5g")
    sev_fit.to_csv(TAB / "13_corridor_severity_fit.csv", index=False, float_format="%.5g")
    log("done")


if __name__ == "__main__":
    main()

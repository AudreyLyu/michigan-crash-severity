"""Robustness of the information-tier evaluation.

  1. Uncertainty: day-clustered bootstrap (200 resamples of test days) for ROC-AUC, PR-AUC lift and top-10%
     capture of the temporal gradient-boosting models, T0-T2, seven counties and Detroit (Detroit rows are
     scored by the region-trained model, as in the main table).
  2. Paired split comparison: temporal and random-split models scored on the SAME rows (2024-25 crashes that
     also fall in the random 20% test set), with a day-bootstrap CI for the difference in lift.
  3. Ablation of the notification tier: T1 minus each field group, and T0 plus each field group (temporal,
     gradient boosting); and the T0 -> T1 gain on test crashes that involve no pedestrian, motorcycle or deer.

Output: outputs/tables/23b_tier_robustness.csv
Usage: python analysis/tier_robustness.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
import severity as sv  # noqa: E402

TAB = sv.TAB
B = 200
GROUPS = {
    "conditions (lighting, weather, surface)": dict(num=[], cat=["light", "wx", "surf"]),
    "crash type and intersection": dict(num=["INTR_INVL_IND"], cat=["ctype"]),
    "road users (pedestrian, bicycle, motorcycle, deer)": dict(num=["PEDESTRIAN", "BICYCLE", "MOTORCYCLE", "DEER"], cat=[]),
    "hit-and-run and driver age": dict(num=["HITNRUN", "YOUNG", "ELDERLY"], cat=[]),
}


def matrix(c, num, cat):
    return pd.concat([c[num].astype(float).fillna(-1), pd.get_dummies(c[cat].astype(str), columns=cat, dtype=float)],
                     axis=1)


def gbt():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)


def metrics(y, p, tie):
    order = np.lexsort((tie, -p))
    top = order[: int(np.ceil(0.10 * len(p)))]
    return dict(roc=roc_auc_score(y, p), lift=average_precision_score(y, p) / y.mean(), top10=y[top].sum() / y.sum())


def main():
    c = sv.load()
    y = c.ka.to_numpy()
    rng = np.random.default_rng(sv.SEED)
    tie = rng.random(len(c))
    temporal_train = c.YEAR.le(2023).to_numpy()
    idx = np.arange(len(c))
    rtr, _ = train_test_split(idx, test_size=0.2, random_state=sv.SEED, stratify=y)
    random_train = np.zeros(len(c), bool)
    random_train[rtr] = True
    detroit = c.detroit.eq(1).to_numpy()
    day = c.day_id.to_numpy()
    rows = []

    tiers = list(sv.TIERS.values())
    spec = {"T0": tiers[0], "T1": {k: tiers[0][k] + tiers[1][k] for k in ("num", "cat")}}
    spec["T2"] = {k: spec["T1"][k] + tiers[2][k] for k in ("num", "cat")}
    preds = {}
    for T, s in spec.items():
        X = matrix(c, s["num"], s["cat"])
        m = gbt().fit(X[temporal_train], y[temporal_train])
        preds[(T, "temporal")] = m.predict_proba(X)[:, 1]
        m = gbt().fit(X[random_train], y[random_train])
        preds[(T, "random")] = m.predict_proba(X)[:, 1]
        print(T, "fitted", flush=True)

    # 1. bootstrap CIs (temporal) and 2. paired split comparison on identical rows
    for scope, smask in [("Seven counties", np.ones(len(c), bool)), ("Detroit", detroit)]:
        test = ~temporal_train & smask
        same = ~temporal_train & ~random_train & smask
        tdays = np.unique(day[test])
        sdays = np.unique(day[same])
        by_day_t = pd.Series(np.flatnonzero(test)).groupby(day[test]).apply(np.array)
        by_day_s = pd.Series(np.flatnonzero(same)).groupby(day[same]).apply(np.array)
        boots_t = [np.concatenate(by_day_t.loc[rng.choice(tdays, len(tdays))].to_list()) for _ in range(B)]
        boots_s = [np.concatenate(by_day_s.loc[rng.choice(sdays, len(sdays))].to_list()) for _ in range(B)]
        for T in spec:
            p = preds[(T, "temporal")]
            point = metrics(y[test], p[test], tie[test])
            bs = pd.DataFrame([metrics(y[b], p[b], tie[b]) for b in boots_t])
            for k in ("roc", "lift", "top10"):
                rows.append(dict(analysis="bootstrap CI, temporal split", scope=scope, tier=T, metric=k,
                                 estimate=point[k], lo=bs[k].quantile(0.025), hi=bs[k].quantile(0.975), n=int(test.sum())))
            pt, pr = preds[(T, "temporal")], preds[(T, "random")]
            et, er = metrics(y[same], pt[same], tie[same]), metrics(y[same], pr[same], tie[same])
            d = [metrics(y[b], pt[b], tie[b])["lift"] - metrics(y[b], pr[b], tie[b])["lift"] for b in boots_s]
            rows.append(dict(analysis="paired split comparison (same rows)", scope=scope, tier=T, metric="lift",
                             temporal=et["lift"], random=er["lift"], estimate=et["lift"] - er["lift"],
                             lo=np.quantile(d, 0.025), hi=np.quantile(d, 0.975), n=int(same.sum())))
        print(scope, "bootstrap done", flush=True)

    # 3. ablation of T1 field groups (temporal, gradient boosting)
    t0, t1 = spec["T0"], spec["T1"]
    abl = {}
    for gname, g in GROUPS.items():
        minus = {k: [x for x in t1[k] if x not in g[k]] for k in ("num", "cat")}
        plus = {k: t0[k] + g[k] for k in ("num", "cat")}
        for label, s in [(f"T1 minus {gname}", minus), (f"T0 plus {gname}", plus)]:
            X = matrix(c, s["num"], s["cat"])
            abl[label] = gbt().fit(X[temporal_train], y[temporal_train]).predict_proba(X)[:, 1]
        print("ablation", gname, flush=True)
    no_special = (c.PEDESTRIAN.eq(0) & c.MOTORCYCLE.eq(0) & c.DEER.eq(0)).to_numpy()
    for scope, smask in [("Seven counties", np.ones(len(c), bool)), ("Detroit", detroit)]:
        test = ~temporal_train & smask
        for label, p in [("T0", preds[("T0", "temporal")]), ("T1", preds[("T1", "temporal")]), *abl.items()]:
            e = metrics(y[test], p[test], tie[test])
            rows.append(dict(analysis="T1 ablation", scope=scope, tier=label, metric="lift", estimate=e["lift"],
                             top10=e["top10"], roc=e["roc"], n=int(test.sum())))
        sub = test & no_special
        for T in ("T0", "T1"):
            e = metrics(y[sub], preds[(T, "temporal")][sub], tie[sub])
            rows.append(dict(analysis="excluding pedestrian, motorcycle and deer crashes", scope=scope, tier=T,
                             metric="lift", estimate=e["lift"], top10=e["top10"], roc=e["roc"], n=int(sub.sum())))
    out = pd.DataFrame(rows)
    out.to_csv(TAB / "23b_tier_robustness.csv", index=False, float_format="%.5g")
    pd.set_option("display.width", 250)
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()

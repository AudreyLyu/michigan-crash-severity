"""Model development with a locked route hold-out.

The first test (rank_models.py) scored every route on 2021-2025, so those outcomes have been seen. From here on:
  * 30% of routes (by route identifier, fixed seed) are LOCKED: their 2021-2025 outcomes are never used for any
    development decision; they are scored once, at the end, for the selected model and the baselines;
  * development decisions use the other 70% of routes, scored on 2021-2025 (the decision horizon), which fixes
    the two-year-horizon mismatch that misled the first cross-validation.
All models train only on pre-2021 data (all routes; pre-2021 outcomes are not test outcomes).

Stage "dev": evaluate every variant on development routes -> outputs/tables/19_dev.csv
Stage "final": refit the selected variant and score locked routes once -> 19_final.csv, 19_final_bootstrap.csv
Usage: python analysis/rank_dev.py dev|final
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rank_models as rm  # noqa: E402  (imports torch, then LightGBM)
import screen_robustness as sr  # noqa: E402
import screen_validation as sv  # noqa: E402

TAB = rm.TAB
t0 = time.time()
LOCK_SEED, LOCK_SHARE = 2026, 0.30
YEARS = {"A": 2, "B": 5, "A2": 3, "B2": 5}
HISTORY_FOR_TEST = {"A": "B", "A2": "B2", "A+A2": "B"}


def log(msg):
    print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)


def win(name):
    d = pd.read_pickle(TAB / f"learn_window_{name}.pkl")
    return d["X"], d["meta"]


def route_split(meta):
    routes = np.sort(meta.pr.unique())
    rng = np.random.default_rng(LOCK_SEED)
    locked = set(rng.choice(routes, int(round(LOCK_SHARE * len(routes))), replace=False))
    is_locked = meta.pr.isin(locked).to_numpy()
    pd.DataFrame({"pr": routes, "locked": [r in locked for r in routes]}).to_csv(TAB / "19_route_split.csv", index=False)
    return is_locked


def evaluate(score, meta, mask, rng, draws=20):
    cand = meta.flag.between(1, 5).to_numpy() & mask
    m, y = meta.miles.to_numpy()[cand], meta.y_ka.to_numpy()[cand].astype(float)
    s = score[cand]
    out = {b: rm.capture(s, m, y, b, rng, draws) for b in rm.BUDGETS}
    c1 = np.where(meta.flag.to_numpy()[cand] == 1, s, -np.inf)
    out["cat1"] = rm.capture(c1, m, y, 0.10, rng, draws)
    return out


def eb5_scores(meta):
    """EB as in screen_validation.py (5-year history, 2016-2020) aligned to the learning frames' node order."""
    f = pd.read_pickle(TAB / "segment_year.pkl")
    seg = sv.segment_frame(f)
    seg["eb_all"] = sr.eb(seg, "crashes_train", 5)
    s = (seg.eb_all / seg.miles).to_numpy()
    return pd.Series(s, index=seg.seg_id).reindex(meta.seg_id).to_numpy()


# ---------------------------------------------------------------------------------------------------------
def gbm_variant(train_windows, w_all, drop, p):
    """Poisson GBM on stacked training windows; target = (K/A + w_all * all crashes) per mile-year."""
    Xs, ys, ws = [], [], []
    cols = None
    for wname in train_windows:
        X, meta = win(wname)
        X = X.drop(columns=[c for c in drop if c in X.columns])
        cols = X.columns
        yrs = YEARS[wname]
        y = (meta.y_ka + w_all * meta.y_all).to_numpy() / (meta.miles.to_numpy() * yrs)
        Xs.append(X.to_numpy(float)); ys.append(y); ws.append(meta.miles.to_numpy() * yrs)
    f = rm.gbm_poisson(np.vstack(Xs), np.concatenate(ys), np.concatenate(ws), p)
    test_name = HISTORY_FOR_TEST["+".join(train_windows)]
    XB, _ = win(test_name)
    return f(XB.drop(columns=[c for c in drop if c in XB.columns]).reindex(columns=cols).to_numpy(float))


def gnn_variant(train_window, p, seeds=3, drop=()):
    XA, metaA = win(train_window)
    XB, _ = win(HISTORY_FOR_TEST[train_window])
    XA = XA.drop(columns=list(drop)); XB = XB.drop(columns=list(drop)).reindex(columns=XA.columns)
    graph = dict(np.load(TAB / "graph_corridor.npz"))
    Ag = rm.adjacency(graph, len(metaA))
    Xa_s, Xb_s = rm.standardize(XA.to_numpy(float), XB.to_numpy(float))
    cand = metaA.flag.between(1, 5).to_numpy()
    full = np.ones(len(metaA), bool)
    return np.mean([rm.nn_train_then_score(Xa_s, Xb_s, Ag, metaA, YEARS[train_window], full, cand, p, rm.SEED + k)
                    for k in range(seeds)], axis=0)


def blend(a, b, w):
    """Rank-average of two scores (w on a)."""
    return w * rankdata(a) / len(a) + (1 - w) * rankdata(b) / len(b)


GBM_P = dict(n=800, leaves=15, mcs=100)
GBM_P_SMALL = dict(n=300, leaves=15, mcs=400)
GNN_P = dict(layers=2, hidden=64, lr=0.005, epochs=300, loss="poisson")


def variants():
    v = {}
    for tw in (["A"], ["A2"], ["A", "A2"]):
        for w_all in (0.0, 0.02, 0.1):
            for p, ptag in ((GBM_P, "800 trees"), (GBM_P_SMALL, "300 trees")):
                name = f"GBM | train {'+'.join(tw)} | target K/A+{w_all:g}*all | {ptag}"
                v[name] = (lambda tw=tw, w_all=w_all, p=p: gbm_variant(tw, w_all, (), p))
        v[f"GBM | train {'+'.join(tw)} | target K/A | no last-year feature"] = (
            lambda tw=tw: gbm_variant(tw, 0.0, ("h_last_year_rate",), GBM_P))
    for tw in ("A", "A2"):
        v[f"GNN | train {tw}"] = (lambda tw=tw: gnn_variant(tw, GNN_P))
        v[f"GNN | train {tw} | no last-year feature"] = (lambda tw=tw: gnn_variant(tw, GNN_P, drop=("h_last_year_rate",)))
    return v


def stage_dev():
    rng = np.random.default_rng(rm.SEED)
    XB, metaB = win("B")
    locked = route_split(metaB)
    dev = ~locked
    scores = {"EB, 5-year history (audit)": eb5_scores(metaB), "EB, 3-year history": XB["eb_all_rate"].to_numpy()}
    for name, fn in variants().items():
        scores[name] = fn()
        log(f"scored {name}")
    # ensembles with EB (5-year) and GNN+GBM, built from the strongest single models on dev routes
    rows = []
    for name, s in scores.items():
        e = evaluate(s, metaB, dev, rng)
        rows.append(dict(variant=name, kind="single", cap10=e[0.10], cap20=e[0.20], cat1=e["cat1"]))
    dev_df = pd.DataFrame(rows)
    dev_df["mean"] = dev_df[["cap10", "cap20"]].mean(axis=1)
    singles = dev_df[~dev_df.variant.str.startswith("EB")].sort_values("mean", ascending=False)
    best_gbm = singles[singles.variant.str.startswith("GBM")].variant.iloc[0]
    best_gnn = singles[singles.variant.str.startswith("GNN")].variant.iloc[0]
    ens = {}
    for w in (0.25, 0.5, 0.75):
        ens[f"Blend: {w:g} x [{best_gnn}] + EB 5-year"] = blend(scores[best_gnn], scores["EB, 5-year history (audit)"], w)
        ens[f"Blend: {w:g} x [{best_gbm}] + EB 5-year"] = blend(scores[best_gbm], scores["EB, 5-year history (audit)"], w)
        ens[f"Blend: {w:g} x [{best_gnn}] + [{best_gbm}]"] = blend(scores[best_gnn], scores[best_gbm], w)
    for name, s in ens.items():
        e = evaluate(s, metaB, dev, rng)
        rows.append(dict(variant=name, kind="blend", cap10=e[0.10], cap20=e[0.20], cat1=e["cat1"]))
    scores.update(ens)
    dev_df = pd.DataFrame(rows)
    dev_df["mean"] = dev_df[["cap10", "cap20"]].mean(axis=1)
    dev_df.sort_values("mean", ascending=False).to_csv(TAB / "19_dev.csv", index=False, float_format="%.5g")
    np.savez_compressed(TAB / "19_dev_scores.npz", names=np.array(list(scores)), **{f"s{k}": v for k, v in enumerate(scores.values())})
    pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 90)
    print(dev_df.sort_values("mean", ascending=False).round(3).to_string(index=False))
    log("dev done")


def stage_final():
    """Score the development-selected variant and the baselines once on the locked routes."""
    rng = np.random.default_rng(rm.SEED + 7)
    XB, metaB = win("B")
    locked = pd.read_csv(TAB / "19_route_split.csv")
    is_locked = metaB.pr.isin(set(locked.pr[locked.locked])).to_numpy()
    dev_df = pd.read_csv(TAB / "19_dev.csv")
    z = np.load(TAB / "19_dev_scores.npz", allow_pickle=True)
    names = list(z["names"])
    scores = {n: z[f"s{k}"] for k, n in enumerate(names)}
    selected = dev_df[~dev_df.variant.str.startswith("EB")].sort_values("mean", ascending=False).variant.iloc[0]
    report = ["EB, 5-year history (audit)", "EB, 3-year history", selected]
    rows = []
    for scope, extra in [("Seven counties", np.ones(len(metaB), bool)), ("Detroit", metaB.detroit.eq(1).to_numpy())]:
        for name in report:
            e = evaluate(scores[name], metaB, is_locked & extra, rng, draws=50)
            rows.append(dict(scope=scope, variant=name, selected=name == selected, cap10=e[0.10], cap20=e[0.20],
                             cat1=e["cat1"]))
    pd.DataFrame(rows).to_csv(TAB / "19_final.csv", index=False, float_format="%.5g")
    # paired route bootstrap on locked routes: selected minus EB 5-year
    cand = metaB.flag.between(1, 5).to_numpy() & is_locked
    idx = np.flatnonzero(cand)
    routes = pd.factorize(metaB.pr)[0]
    groups = pd.Series(idx).groupby(routes[idx]).apply(np.array).to_list()
    mi, y, fl = metaB.miles.to_numpy(), metaB.y_ka.to_numpy().astype(float), metaB.flag.to_numpy()
    boot = []
    for r in range(500):
        pk = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        for b in rm.BUDGETS:
            d = (rm.capture(scores[selected][pk], mi[pk], y[pk], b, rng)
                 - rm.capture(scores["EB, 5-year history (audit)"][pk], mi[pk], y[pk], b, rng))
            boot.append(dict(rep=r, setting="all candidates", budget=b, diff=d))
        s1 = np.where(fl[pk] == 1, scores[selected][pk], -np.inf)
        e1 = np.where(fl[pk] == 1, scores["EB, 5-year history (audit)"][pk], -np.inf)
        boot.append(dict(rep=r, setting="within category 1", budget=0.10,
                         diff=rm.capture(s1, mi[pk], y[pk], 0.10, rng) - rm.capture(e1, mi[pk], y[pk], 0.10, rng)))
    bt = pd.DataFrame(boot)
    bt.to_csv(TAB / "19_final_bootstrap.csv", index=False, float_format="%.5g")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(bt.groupby(["setting", "budget"])["diff"].describe(percentiles=[0.025, 0.975]).round(4).to_string())
    log(f"final done; selected = {selected}")


if __name__ == "__main__":
    {"dev": stage_dev, "final": stage_final}[sys.argv[1]]()

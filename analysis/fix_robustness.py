"""Robustness of the learned-ranking result. Uses saved scores only; no model is refitted.

1. Classical pool: EB (5- and 3-year history, all crashes), EB on K/A (5 and 3 years), severity-adjusted EB
   (EB on all crashes times a shrunken K/A share per crash by Detroit x functional class, 2016-2020 crashes only),
   and a classical rank blend (EB all + EB K/A).
2. Ex-ante learned rankings: the models of rank_models.py (trained and selected before 2021) blended 50:50 by rank
   with EB. Scored on all routes and on the locked routes, with paired route-bootstrap intervals.
3. Repeated route splits (200 draws, 70/30): in each, select the best learned ranking among the development pool
   (25 single models; 9 blends rebuilt from that split's best boosting and GNN models) and, separately, the best
   classical ranking, on the 70%; score both on the 30%. Also leave-one-county-out (spatial blocks).
4. Where the gain comes from: Detroit and Wayne shares of selected miles; a county-stratified budget (each county
   ranks 10% of its own candidate miles).
5. Within category 1: noise ceiling on the locked routes, relative gain with interval, and a selection made for
   the within-category-1 decision itself (on development routes, scored once on locked routes).
6. Uncertainty for secondary locked-route contrasts (Detroit; against EB on three years; against severity-adjusted
   EB) and the gap-closed range implied by the ceiling interval.
Outputs: outputs/tables/21_*.csv
Usage: python analysis/fix_robustness.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
import screen_robustness as sr  # noqa: E402
import screen_validation as sv  # noqa: E402

TAB = Path(__file__).resolve().parents[1] / "outputs" / "tables"
rng = np.random.default_rng(2028)
BUDGETS = (0.10, 0.20)
WEIGHTS = (0.25, 0.5, 0.75)


def capture(score, miles, y, b, draws=1):
    out = []
    for _ in range(draws):
        order = np.lexsort((rng.random(len(score)), -score))
        take = order[np.cumsum(miles[order]) <= b * miles.sum() + 1e-12]
        out.append(y[take].sum() / y.sum())
    return float(np.mean(out))


def rk(s):
    return rankdata(s) / len(s)


# ---------------------------------------------------------------------------------------------------------
def load():
    d = pd.read_pickle(TAB / "learn_window_B.pkl")
    X, meta = d["X"], d["meta"]
    county = X[[c for c in X.columns if c.startswith("county_")]].idxmax(axis=1).str.replace("county_", "")
    meta = meta.assign(county=county.to_numpy(), nfc=X.filter(like="nfc_").idxmax(axis=1).to_numpy())
    split = pd.read_csv(TAB / "19_route_split.csv")
    locked = meta.pr.isin(set(split.pr[split.locked])).to_numpy()
    z = np.load(TAB / "19_dev_scores.npz", allow_pickle=True)
    dev_scores = {n: z[f"s{k}"] for k, n in enumerate(z["names"])}
    z1 = np.load(TAB / "18_rank_scores.npz", allow_pickle=True)
    assert (z1["seg_id"] == meta.seg_id.to_numpy()).all()
    p1 = {k: z1[k] for k in z1.files if k != "seg_id"}
    return X, meta, locked, dev_scores, p1


def classical_pool(X, meta, dev_scores):
    f = pd.read_pickle(TAB / "segment_year.pkl")
    seg = sv.segment_frame(f)
    seg["eb_ka5"] = sr.eb(seg, "ka_train", 5)
    eb_ka5 = pd.Series((seg.eb_ka5 / seg.miles).to_numpy(), index=seg.seg_id).reindex(meta.seg_id).to_numpy()
    eb5 = dev_scores["EB, 5-year history (audit)"]
    eb3 = X["eb_all_rate"].to_numpy()
    eb_ka3 = X["eb_ka_rate"].to_numpy()
    # K/A share per crash by Detroit x functional class, 2016-2020, all corridor segments; shrunk to the mean
    g = f[f.YEAR.le(2020) & f.seg_id.isin(meta.seg_id)].groupby("seg_id")[["crashes", "ka"]].sum().reindex(meta.seg_id).fillna(0)
    key = meta.detroit.astype(str).to_numpy() + "_" + meta.nfc.astype(str).to_numpy()
    grp = g.groupby(key).sum()
    p0 = grp.ka.sum() / grp.crashes.sum()
    share = ((grp.ka + 500 * p0) / (grp.crashes + 500)).reindex(key).to_numpy()
    pool = {"EB, 5-year": eb5, "EB, 3-year": eb3, "EB on K/A, 5-year": eb_ka5, "EB on K/A, 3-year": eb_ka3,
            "Severity-adjusted EB, 5-year": eb5 * share, "Severity-adjusted EB, 3-year": eb3 * share,
            "Classical blend (EB all + EB K/A)": 0.5 * rk(eb5) + 0.5 * rk(eb_ka5)}
    pd.DataFrame({"group": grp.index, "crashes": grp.crashes, "ka": grp.ka,
                  "share_shrunk": (grp.ka + 500 * p0) / (grp.crashes + 500)}).to_csv(TAB / "21_severity_share.csv", index=False)
    return pool


def evaluate(s, meta, mask, draws=1):
    cand = meta.flag.between(1, 5).to_numpy() & mask
    m, y = meta.miles.to_numpy()[cand], meta.y_ka.to_numpy()[cand].astype(float)
    out = {b: capture(s[cand], m, y, b, draws) for b in BUDGETS}
    c1 = np.where(meta.flag.to_numpy()[cand] == 1, s[cand], -np.inf)
    out["cat1"] = capture(c1, m, y, 0.10, draws)
    return out


def route_groups(meta, mask):
    cand = meta.flag.between(1, 5).to_numpy() & mask
    idx = np.flatnonzero(cand)
    return pd.Series(idx).groupby(pd.factorize(meta.pr)[0][idx]).apply(np.array).to_list()


def paired_boot(a, b, meta, mask, reps=500, within_cat1=False, budget=0.10):
    groups = route_groups(meta, mask)
    mi, y, fl = meta.miles.to_numpy(), meta.y_ka.to_numpy().astype(float), meta.flag.to_numpy()
    out = []
    for _ in range(reps):
        pk = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        sa, sb = a[pk], b[pk]
        if within_cat1:
            sa, sb = np.where(fl[pk] == 1, sa, -np.inf), np.where(fl[pk] == 1, sb, -np.inf)
        out.append(capture(sa, mi[pk], y[pk], budget) - capture(sb, mi[pk], y[pk], budget))
    return np.array(out)


# ---------------------------------------------------------------------------------------------------------
def main():
    X, meta, locked, dev_scores, p1 = load()
    allr = np.ones(len(meta), bool)
    cand = meta.flag.between(1, 5).to_numpy()
    classical = classical_pool(X, meta, dev_scores)
    eb5, eb3 = classical["EB, 5-year"], classical["EB, 3-year"]
    selected = pd.read_csv(TAB / "19_dev.csv")
    selected = selected[~selected.variant.str.startswith("EB")].sort_values("mean", ascending=False).variant.iloc[0]
    sel = dev_scores[selected]
    rows = []

    # 1-2. classical pool and ex-ante blends, all routes and locked routes
    exante = {"P1 boosting (CV choice)": p1["GBM-Poisson_(K/A)"], "P1 GNN": p1["GNN-Poisson"],
              "P1 boosting (CV choice) + EB 5-year, 50:50": 0.5 * rk(p1["GBM-Poisson_(K/A)"]) + 0.5 * rk(eb5),
              "P1 GNN + EB 5-year, 50:50": 0.5 * rk(p1["GNN-Poisson"]) + 0.5 * rk(eb5),
              "P1 boosting (CV choice) + EB 3-year, 50:50": 0.5 * rk(p1["GBM-Poisson_(K/A)"]) + 0.5 * rk(eb3),
              "P2 selected (GNN + EB 5-year)": sel}
    for scope, mask in [("all routes", allr), ("locked routes", locked)]:
        for name, s in {**classical, **exante}.items():
            e = evaluate(s, meta, mask, draws=20)
            rows.append(dict(scope=scope, ranking=name, cap10=e[0.10], cap20=e[0.20], cat1=e["cat1"]))
    pool = pd.DataFrame(rows)
    pool.to_csv(TAB / "21_pool.csv", index=False, float_format="%.5g")
    print(pool.round(3).to_string(index=False))

    # paired intervals for headline contrasts
    brow = []
    contrasts = [("P2 selected vs EB 3-year", sel, eb3, locked), ("P2 selected vs severity-adjusted EB 5-year", sel,
                 classical["Severity-adjusted EB, 5-year"], locked),
                 ("P1 boosting + EB vs EB 5-year (all routes)", exante["P1 boosting (CV choice) + EB 5-year, 50:50"], eb5, allr),
                 ("P1 boosting + EB vs EB 5-year (locked routes)", exante["P1 boosting (CV choice) + EB 5-year, 50:50"], eb5, locked),
                 ("P1 boosting + EB vs EB 3-year (all routes)", exante["P1 boosting (CV choice) + EB 3-year, 50:50"], eb3, allr),
                 ("P1 GNN + EB vs EB 5-year (all routes)", exante["P1 GNN + EB 5-year, 50:50"], eb5, allr),
                 ("P1 GNN vs P1 MLP (all routes)", p1["GNN-Poisson"], p1["MLP-Poisson"], allr),
                 ("P2 selected vs EB 5-year, Detroit (locked)", sel, eb5, locked & meta.detroit.eq(1).to_numpy())]
    for name, a, b, mask in contrasts:
        for budget in BUDGETS:
            d = 100 * paired_boot(a, b, meta, mask, reps=500, budget=budget)
            brow.append(dict(contrast=name, budget=budget, setting="all candidates", mean=d.mean(),
                             lo=np.quantile(d, 0.025), hi=np.quantile(d, 0.975)))
    d = 100 * paired_boot(sel, eb5, meta, locked, reps=500, within_cat1=True)
    brow.append(dict(contrast="P2 selected vs EB 5-year (locked)", budget=0.10, setting="within category 1",
                     mean=d.mean(), lo=np.quantile(d, 0.025), hi=np.quantile(d, 0.975)))
    boot = pd.DataFrame(brow)
    boot.to_csv(TAB / "21_contrasts.csv", index=False, float_format="%.5g")
    print(boot.round(2).to_string(index=False))

    # 3. repeated route splits with selection redone; classical selection in parallel
    singles = {n: s for n, s in dev_scores.items() if not n.startswith(("EB", "Blend"))}
    ranks = {n: rk(s) for n, s in singles.items()}
    r_eb5 = rk(eb5)
    routes = np.sort(meta.pr.unique())
    mi, y, fl = meta.miles.to_numpy(), meta.y_ka.to_numpy().astype(float), meta.flag.to_numpy()

    def meancap(s, mask):
        c = cand & mask
        return 0.5 * (capture(s[c], mi[c], y[c], 0.10) + capture(s[c], mi[c], y[c], 0.20))

    def learned_pool(dev):
        sc = {n: meancap(s, dev) for n, s in singles.items()}
        bg = max((n for n in sc if n.startswith("GBM")), key=sc.get)
        bn = max((n for n in sc if n.startswith("GNN")), key=sc.get)
        pool = dict(singles)
        for w in WEIGHTS:
            pool[f"{w} GNN + EB"] = w * ranks[bn] + (1 - w) * r_eb5
            pool[f"{w} GBM + EB"] = w * ranks[bg] + (1 - w) * r_eb5
            pool[f"{w} GNN + GBM"] = w * ranks[bn] + (1 - w) * ranks[bg]
        for n in [k for k in pool if k not in sc]:
            sc[n] = meancap(pool[n], dev)
        best = max(sc, key=sc.get)
        return best, pool[best]

    srow = []
    for r in range(200):
        lk = meta.pr.isin(set(rng.choice(routes, int(round(0.3 * len(routes))), replace=False))).to_numpy()
        dev = ~lk
        lname, ls = learned_pool(dev)
        csc = {n: meancap(s, dev) for n, s in classical.items()}
        cname = max(csc, key=csc.get)
        c = cand & lk
        for b in BUDGETS:
            capL, capC = capture(ls[c], mi[c], y[c], b), capture(classical[cname][c], mi[c], y[c], b)
            srow.append(dict(rep=r, budget=b, learned=lname, classical=cname, cap_learned=capL, cap_classical=capC,
                             cap_eb5=capture(eb5[c], mi[c], y[c], b), cap_eb3=capture(eb3[c], mi[c], y[c], b)))
    rs = pd.DataFrame(srow)
    rs.to_csv(TAB / "21_repeated_splits.csv", index=False, float_format="%.5g")
    for b in BUDGETS:
        q = rs[rs.budget == b]
        for base in ("cap_eb5", "cap_eb3", "cap_classical"):
            d = 100 * (q.cap_learned - q[base])
            print(f"repeated splits, {b:.0%}: learned - {base}: mean {d.mean():+.2f} [{d.quantile(.025):+.2f}, {d.quantile(.975):+.2f}]")
    print(rs[rs.budget == 0.1].learned.value_counts().head(5).to_string())
    print(rs[rs.budget == 0.1].classical.value_counts().to_string())

    # leave-one-county-out (spatial blocks): select on the other counties, score the held-out county
    crow = []
    for cty in sorted(meta.county.unique()):
        held = meta.county.eq(cty).to_numpy()
        if (cand & held).sum() < 200:
            continue
        lname, ls = learned_pool(~held)
        csc = {n: meancap(s, ~held) for n, s in classical.items()}
        cname = max(csc, key=csc.get)
        c = cand & held
        for b in BUDGETS:
            crow.append(dict(county=cty, budget=b, n_cand=int(c.sum()), ka=int(y[c].sum()), learned=lname, classical=cname,
                             cap_learned=capture(ls[c], mi[c], y[c], b, 20), cap_classical=capture(classical[cname][c], mi[c], y[c], b, 20),
                             cap_eb5=capture(eb5[c], mi[c], y[c], b, 20)))
    lc = pd.DataFrame(crow)
    lc.to_csv(TAB / "21_loco.csv", index=False, float_format="%.5g")
    print(lc.round(3).to_string(index=False))

    # 4. where the gain comes from (locked routes, 10%)
    grow = []
    c = cand & locked
    for name, s in [("EB, 5-year", eb5), ("EB, 3-year", eb3), ("Severity-adjusted EB, 5-year", classical["Severity-adjusted EB, 5-year"]),
                    ("P2 selected (GNN + EB 5-year)", sel)]:
        order = np.lexsort((rng.random(c.sum()), -s[c]))
        take = order[np.cumsum(mi[c][order]) <= 0.10 * mi[c].sum() + 1e-12]
        det = meta.detroit.to_numpy()[c][take] == 1
        way = meta.county.to_numpy()[c][take] == "Wayne"
        # county-stratified budget: each county ranks 10% of its own candidate miles
        strat_num = 0.0
        for cty in np.unique(meta.county.to_numpy()[c]):
            cc = c & meta.county.eq(cty).to_numpy()
            o = np.lexsort((rng.random(cc.sum()), -s[cc]))
            t = o[np.cumsum(mi[cc][o]) <= 0.10 * mi[cc].sum() + 1e-12]
            strat_num += y[cc][t].sum()
        # Detroit / rest stratified
        dr_num = 0.0
        for part in (meta.detroit.eq(1).to_numpy(), meta.detroit.ne(1).to_numpy()):
            cc = c & part
            o = np.lexsort((rng.random(cc.sum()), -s[cc]))
            t = o[np.cumsum(mi[cc][o]) <= 0.10 * mi[cc].sum() + 1e-12]
            dr_num += y[cc][t].sum()
        grow.append(dict(ranking=name, detroit_mile_share=mi[c][take][det].sum() / mi[c][take].sum(),
                         wayne_mile_share=mi[c][take][way].sum() / mi[c][take].sum(),
                         cap10=y[c][take].sum() / y[c].sum(), cap10_county_strat=strat_num / y[c].sum(),
                         cap10_detroit_strat=dr_num / y[c].sum()))
    geo = pd.DataFrame(grow)
    geo.to_csv(TAB / "21_geography.csv", index=False, float_format="%.5g")
    print(geo.round(3).to_string(index=False))

    # 5. within category 1: ceiling on locked routes; selection for the within-category-1 decision
    seg = sv.segment_frame(pd.read_pickle(TAB / "segment_year.pkl"))
    full = seg.assign(ka_all=seg.ka_train + seg.ka_test)
    mu10, a10 = sr.spf(full, "ka_all", 10)
    shape = pd.Series(1 / a10 + full.ka_all.to_numpy(), index=full.seg_id).reindex(meta.seg_id).to_numpy()
    scale = pd.Series(a10 * mu10 / (1 + a10 * mu10), index=full.seg_id).reindex(meta.seg_id).to_numpy()
    c = cand & locked
    caps = []
    for _ in range(500):
        theta = rng.gamma(shape[c], scale[c]) / 2
        ysim = rng.poisson(theta)
        if ysim.sum() == 0:
            continue
        t1 = np.where(fl[c] == 1, theta / mi[c], -np.inf)
        o = np.lexsort((rng.random(c.sum()), -t1))
        take = o[np.cumsum(mi[c][o]) <= 0.10 * mi[c].sum() + 1e-12]
        caps.append(ysim[take].sum() / ysim.sum())
    within = [dict(item="noise ceiling within category 1 (locked, 10%)", value=np.mean(caps),
                   lo=np.quantile(caps, 0.025), hi=np.quantile(caps, 0.975))]
    dev = ~locked
    allpool = {**{n: s for n, s in dev_scores.items() if not n.startswith("EB")}, **classical}

    def cat1cap(s, mask):
        cc = cand & mask
        return capture(np.where(fl[cc] == 1, s[cc], -np.inf), mi[cc], y[cc], 0.10, 20)

    sc1 = {n: cat1cap(s, dev) for n, s in allpool.items()}
    best1 = max(sc1, key=sc1.get)
    within += [dict(item=f"selected for within-category-1 capture on dev routes: {best1}", value=sc1[best1], lo=np.nan, hi=np.nan),
               dict(item="that selection, locked routes", value=cat1cap(allpool[best1], locked), lo=np.nan, hi=np.nan),
               dict(item="EB 5-year within category 1, locked routes", value=cat1cap(eb5, locked), lo=np.nan, hi=np.nan),
               dict(item="EB 5-year within category 1, dev routes", value=sc1["EB, 5-year"], lo=np.nan, hi=np.nan)]
    d = 100 * paired_boot(allpool[best1], eb5, meta, locked, reps=500, within_cat1=True)
    within.append(dict(item="within-category-1 selection minus EB 5-year, locked (points)", value=d.mean(),
                       lo=np.quantile(d, 0.025), hi=np.quantile(d, 0.975)))
    k1 = y[c][fl[c] == 1].sum()
    within.append(dict(item="K/A crashes in category 1, locked routes", value=k1, lo=np.nan, hi=np.nan))
    wt = pd.DataFrame(within)
    wt.to_csv(TAB / "21_within_cat1.csv", index=False, float_format="%.5g")
    print(wt.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

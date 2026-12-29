"""Learned rankings of road-diet candidates, compared with crash history.

Decision: rank screened road-diet candidates so that the top b% of candidate miles holds as many future K/A
crashes as possible. Every model outputs a score per segment = estimated K/A per mile; selection takes the
highest scores until the mileage budget is spent.

Model families x training objectives
  EB                 Empirical Bayes on all crashes (history window), the best ranking without learning
  GBM-Poisson        LightGBM, Poisson loss on the K/A rate (or the all-crash rate), weight = miles
  GBM-DF             LightGBM, decision-focused: custom objective = -soft budgeted capture on candidates
                     + lambda * Poisson NLL on all corridor segments
  MLP-{Poisson,DF}   neural network on the same features (a graph network with no message passing)
  GNN-{Poisson,DF}   GraphSAGE (mean aggregation) over the road graph, two heads (K/A, all crashes)
Soft budgeted capture: p_i = sigmoid((s_i - tau) / T), tau set so that sum(miles_i * p_i) = b * total miles;
loss = -sum(y_i p_i) / sum(y_i), averaged over b in {10%, 20%}.

Protocol (no leakage): select on window A (history 2016-18 -> K/A 2019-20) by 5-fold route-grouped
cross-validation (out-of-fold capture at 10% and 20% among candidates); refit the selected configuration of
each family on all of window A; score window B (history 2018-20 -> K/A 2021-25) once.

Outputs: outputs/tables/18_rank_cv.csv, 18_rank_test.csv, 18_rank_bootstrap.csv
Usage: python analysis/rank_models.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch  # noqa: F401  (load torch's OpenMP runtime first; LightGBM reuses it)
import lightgbm as lgb
from sklearn.model_selection import GroupKFold

TAB = Path(__file__).resolve().parents[1] / "outputs" / "tables"
SEED = 6000
BUDGETS = (0.10, 0.20)
t0 = time.time()
torch.set_num_threads(8)


def log(msg):
    print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------------------
def capture(score, miles, y, b, rng, draws=1):
    out = []
    for _ in range(draws):
        order = np.lexsort((rng.random(len(score)), -score))
        take = order[np.cumsum(miles[order]) <= b * miles.sum() + 1e-12]
        out.append(y[take].sum() / y.sum())
    return float(np.mean(out))


def soft_tau(s, miles, b, T):
    lo, hi = s.min() - 20 * T, s.max() + 20 * T
    target = b * miles.sum()
    for _ in range(60):
        mid = (lo + hi) / 2
        if (miles / (1 + np.exp(-(s - mid) / T))).sum() > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def df_grad(sc, miles, y, Tf):
    """Exact gradient of soft budgeted capture w.r.t. the scores, including the threshold's dependence on all
    scores (budget constraint sum(miles * p) = b * total miles). For each budget b:
        dC/ds_i = p'_i (y_i - miles_i * rho_tau) / sum(y),   p' = p(1 - p) / T,
        rho_tau = sum(y p') / sum(miles p')   (outcome density at the threshold).
    Averaged over BUDGETS. Returns (gradient of the capture, curvature bound used as a Hessian)."""
    T = Tf * max(float(sc.std()), 0.5)
    g = np.zeros_like(sc)
    Y = max(float(y.sum()), 1.0)
    for b in BUDGETS:
        tau = soft_tau(sc, miles, b, T)
        p = 1 / (1 + np.exp(-(sc - tau) / T))
        pp = p * (1 - p) / T
        rho = (y * pp).sum() / max((miles * pp).sum(), 1e-12)
        g += pp * (y - miles * rho) / Y / len(BUDGETS)
    return g, T


# ---------------------------------------------------------------------------------------------------------
# LightGBM models
def gbm_poisson(Xtr, ytr, wtr, params, off_tr=None, off_fn=None):
    """Poisson boosting on the rate; with off_tr, boosting starts from an offset (log EB rate) and learns
    multiplicative corrections to it."""
    m = lgb.LGBMRegressor(objective="poisson", n_estimators=params["n"], learning_rate=0.03,
                          num_leaves=params["leaves"], min_child_samples=params["mcs"], subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED, verbose=-1)
    if off_tr is None:
        m.fit(Xtr, ytr, sample_weight=wtr)
        return lambda X: np.log(np.maximum(m.predict(X), 1e-12))
    m.fit(Xtr, ytr, sample_weight=wtr, init_score=off_tr)
    return lambda X: m.predict(X, raw_score=True) + off_fn(X)


def gbm_df(Xtr, ytr_rate, miles, cand, params, off_tr=None, off_fn=None):
    """Decision-focused boosting on s = log K/A rate per mile-year. Loss = lam * Poisson NLL (all segments)
    - (1 - lam) * N_cand * soft budgeted capture (candidates), with the exact capture gradient (df_grad) and a
    curvature bound as its Hessian. Optionally starts from an offset (log EB rate)."""
    y_count = ytr_rate * miles
    lam, Tf = params["lam"], params["T"]
    ycand, mc = y_count[cand], miles[cand]
    ncand = int(cand.sum())

    def fobj(y_true, preds):                 # LightGBM sklearn API passes (y_true, y_pred); y_true is a dummy here
        s = preds
        mu = np.exp(s) * miles
        g = lam * (mu - y_count)
        h = lam * mu + 1e-3
        gd, T = df_grad(s[cand], mc, ycand, Tf)
        scale = (1 - lam) * ncand
        g[cand] -= scale * gd
        h[cand] += scale * 0.25 / (T * max(ycand.sum(), 1))          # curvature bound: Newton step ~ O(1)
        return g, h

    init = np.full(len(Xtr), np.log(max(y_count.sum() / miles.sum(), 1e-6))) if off_tr is None else off_tr
    m = lgb.LGBMRegressor(objective=fobj, n_estimators=params["n"], learning_rate=0.03, num_leaves=params["leaves"],
                          min_child_samples=params["mcs"], subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                          reg_lambda=1.0, random_state=SEED, verbose=-1)
    m.fit(Xtr, np.zeros(len(Xtr)), init_score=init)
    if off_tr is None:
        c0 = float(init[0])
        return lambda X: m.predict(X, raw_score=True) + c0
    return lambda X: m.predict(X, raw_score=True) + off_fn(X)


# ---------------------------------------------------------------------------------------------------------
# Neural models (MLP = GNN without message passing)
class SAGE(torch.nn.Module):
    def __init__(self, d, hidden, layers):
        super().__init__()
        self.layers = layers
        self.inp = torch.nn.Linear(d, hidden)
        self.self_lin = torch.nn.ModuleList([torch.nn.Linear(hidden, hidden) for _ in range(layers)])
        self.nbr_lin = torch.nn.ModuleList([torch.nn.Linear(hidden, hidden, bias=False) for _ in range(layers)])
        self.head = torch.nn.Linear(hidden, 2)               # log K/A rate, log all-crash rate
        self.drop = torch.nn.Dropout(0.1)

    def forward(self, x, A):
        h = torch.relu(self.inp(x))
        for k in range(self.layers):
            h = torch.relu(self.self_lin[k](h) + self.nbr_lin[k](torch.sparse.mm(A, h)))
            h = self.drop(h)
        return self.head(h)


def adjacency(graph, n):
    src = np.concatenate([graph["edge_src"], graph["edge_dst"]])
    dst = np.concatenate([graph["edge_dst"], graph["edge_src"]])
    deg = np.bincount(dst, minlength=n).astype(np.float32)
    vals = 1.0 / np.maximum(deg[dst], 1)
    return torch.sparse_coo_tensor(np.stack([dst, src]), vals.astype(np.float32), (n, n)).coalesce()


def standardize(Xa, Xb):
    mu, sd = Xa.mean(0), Xa.std(0) + 1e-6
    return (Xa - mu) / sd, (Xb - mu) / sd


# ---------------------------------------------------------------------------------------------------------
CONFIGS = {
    "GBM-Poisson (K/A)": [dict(target="ka", n=n, leaves=l, mcs=c) for n in (300, 800) for l in (15, 31) for c in (100, 400)],
    "GBM-Poisson (all crashes)": [dict(target="all", n=n, leaves=l, mcs=c) for n in (300, 800) for l in (15, 31) for c in (100, 400)],
    "GBM-Poisson (K/A, EB offset)": [dict(target="ka", init="eb", n=n, leaves=l, mcs=c) for n in (100, 300)
                                     for l in (15, 31) for c in (100, 400)],
    "GBM-DF": [dict(n=n, leaves=15, mcs=200, lam=lam, T=T, init=i) for n in (300, 600) for lam in (0.3, 0.7)
               for T in (0.1, 0.3) for i in ("const", "eb")],
    "MLP-Poisson": [dict(layers=0, hidden=64, lr=0.005, epochs=e, loss="poisson") for e in (150, 300)],
    "MLP-DF": [dict(layers=0, hidden=64, lr=0.005, epochs=300, loss="df", lam=lam, T=0.2) for lam in (0.3, 0.7)],
    "GNN-Poisson": [dict(layers=L, hidden=64, lr=0.005, epochs=300, loss="poisson") for L in (1, 2)],
    "GNN-DF": [dict(layers=L, hidden=64, lr=0.005, epochs=300, loss="df", lam=lam, T=0.2) for L in (1, 2)
               for lam in (0.3, 0.7)],
}
EB_KA_COL = None        # set in main: column of the EB K/A rate (per mile-year)
NN_SEEDS = 2            # seeds averaged per neural fit (cross-validation); the final refit uses 3


def fit_predict(family, p, XA, metaA, XB_like, train_mask, A_graph, yearsA):
    """Fit on window-A rows in train_mask; return scores for the rows of XB_like (same node order)."""
    miles = metaA.miles.to_numpy()
    cand = metaA.flag.between(1, 5).to_numpy()
    off_fn = (lambda X: np.log(np.maximum(X[:, EB_KA_COL], 1e-6))) if p.get("init") == "eb" else None
    off_tr = off_fn(XA[train_mask]) if off_fn else None
    if family.startswith("GBM-Poisson"):
        y = (metaA.y_ka if p["target"] == "ka" else metaA.y_all).to_numpy()
        f = gbm_poisson(XA[train_mask], (y / (miles * yearsA))[train_mask], (miles * yearsA)[train_mask], p,
                        off_tr, off_fn)
        return f(XB_like)
    if family == "GBM-DF":
        y_rate = metaA.y_ka.to_numpy() / (miles * yearsA)
        sel = train_mask
        f = gbm_df(XA[sel], y_rate[sel], (miles * yearsA)[sel], cand[sel], p, off_tr, off_fn)
        return f(XB_like)
    # neural: transductive on the graph; standardize with window-A statistics
    Xa_s, Xb_s = standardize(XA, XB_like)
    preds = []
    for k in range(NN_SEEDS):                                 # average over seeds for stability
        preds.append(nn_train_then_score(Xa_s, Xb_s, A_graph, metaA, yearsA, train_mask, cand, p, SEED + k))
    return np.mean(preds, axis=0)


def nn_train_then_score(Xa_s, Xb_s, A_graph, metaA, yearsA, train_mask, cand, p, seed):
    torch.manual_seed(seed)
    x_a = torch.tensor(Xa_s, dtype=torch.float32)
    x_b = torch.tensor(Xb_s, dtype=torch.float32)
    miles = metaA.miles.to_numpy()
    m_t = torch.tensor(miles * yearsA, dtype=torch.float32)
    yk = torch.tensor(metaA.y_ka.to_numpy(), dtype=torch.float32)
    ya = torch.tensor(metaA.y_all.to_numpy(), dtype=torch.float32)
    tr = torch.tensor(train_mask)
    trc = torch.tensor(train_mask & cand)
    model = SAGE(x_a.shape[1], p["hidden"], p["layers"])
    opt = torch.optim.Adam(model.parameters(), lr=p["lr"], weight_decay=1e-4)
    base = torch.log(yk[tr].sum() / m_t[tr].sum())
    for _ in range(p["epochs"]):
        model.train(); opt.zero_grad()
        out = model(x_a, A_graph)
        sk = out[:, 0] + base
        sa = out[:, 1] + torch.log(ya[tr].sum() / m_t[tr].sum())
        mu_k, mu_a = torch.exp(sk) * m_t, torch.exp(sa) * m_t
        nll = ((mu_k - yk * torch.log(mu_k + 1e-12)) + 0.5 * (mu_a - ya * torch.log(mu_a + 1e-12)))[tr].mean()
        loss = nll
        if p["loss"] == "df":
            sc = sk[trc]
            gd, _ = df_grad(sc.detach().numpy().astype(float), (m_t[trc] / yearsA).numpy().astype(float),
                            yk[trc].numpy().astype(float), p["T"])
            # surrogate whose gradient equals the exact soft-capture gradient (scaled per candidate)
            soft = (torch.tensor(gd, dtype=torch.float32) * sc).sum()
            loss = p["lam"] * nll - (1 - p["lam"]) * soft
        loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        return (model(x_b, A_graph)[:, 0] + base).numpy()


def load():
    A = pd.read_pickle(TAB / "learn_window_A.pkl"); B = pd.read_pickle(TAB / "learn_window_B.pkl")
    cols = list(A["X"].columns)
    XA, metaA = A["X"].to_numpy(dtype=float), A["meta"]
    XB, metaB = B["X"].reindex(columns=cols).to_numpy(dtype=float), B["meta"]
    graph = dict(np.load(TAB / "graph_corridor.npz"))
    global EB_KA_COL
    EB_KA_COL = cols.index("eb_ka_rate")
    return cols, XA, metaA, XB, metaB, adjacency(graph, len(metaA))


def stage_cv(families):
    """Route-grouped 5-fold CV on window A; merges rows into 18_rank_cv.csv (replacing these families)."""
    rng = np.random.default_rng(SEED)
    cols, XA, metaA, XB, metaB, Ag = load()
    n, yearsA = len(metaA), 2
    candA = metaA.flag.between(1, 5).to_numpy()
    milesA, ykaA = metaA.miles.to_numpy(), metaA.y_ka.to_numpy().astype(float)
    folds = list(GroupKFold(n_splits=5).split(XA, groups=metaA.pr.to_numpy()))
    rows = []
    if "EB, all crashes" in families:
        eb = XA[:, cols.index("eb_all_rate")]
        for b in BUDGETS:
            rows.append(dict(family="EB, all crashes", config="{}", budget=b,
                             capture=capture(eb[candA], milesA[candA], ykaA[candA], b, rng, draws=20)))
    for family in [f for f in families if f in CONFIGS]:
        for ci, p in enumerate(CONFIGS[family]):
            oof = np.zeros(n)
            for tr_idx, te_idx in folds:
                train_mask = np.zeros(n, bool); train_mask[tr_idx] = True
                oof[te_idx] = fit_predict(family, p, XA, metaA, XA, train_mask, Ag, yearsA)[te_idx]
            caps = {b: capture(oof[candA], milesA[candA], ykaA[candA], b, rng, draws=20) for b in BUDGETS}
            for b in BUDGETS:
                rows.append(dict(family=family, config=repr(p), budget=b, capture=caps[b]))
            log(f"{family} cfg {ci + 1}/{len(CONFIGS[family])}: CV capture 10% {caps[0.10]:.3f}, 20% {caps[0.20]:.3f}")
    new = pd.DataFrame(rows)
    path = TAB / "18_rank_cv.csv"
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[~old.family.isin(new.family.unique())], new], ignore_index=True)
    new.to_csv(path, index=False, float_format="%.5g")


def stage_test():
    """Refit each family's CV-selected configuration on all of window A; score window B once."""
    import ast
    global NN_SEEDS
    NN_SEEDS = 3
    rng = np.random.default_rng(SEED + 1)
    cols, XA, metaA, XB, metaB, Ag = load()
    n, yearsA = len(metaA), 2
    cv = pd.read_csv(TAB / "18_rank_cv.csv")
    sel = (cv.groupby(["family", "config"]).capture.mean().reset_index()
           .sort_values("capture", ascending=False).groupby("family").head(1))
    candB = metaB.flag.between(1, 5).to_numpy()
    milesB, ykaB = metaB.miles.to_numpy(), metaB.y_ka.to_numpy().astype(float)
    detB, cat1 = metaB.detroit.eq(1).to_numpy(), metaB.flag.eq(1).to_numpy()
    scores = {"EB, all crashes": XB[:, cols.index("eb_all_rate")]}
    full = np.ones(n, bool)
    for r in sel.itertuples():
        if r.family in CONFIGS:
            scores[r.family] = fit_predict(r.family, ast.literal_eval(r.config), XA, metaA, XB, full, Ag, yearsA)
            log(f"refit {r.family} with {r.config} (CV mean capture {r.capture:.3f})")
    np.savez_compressed(TAB / "18_rank_scores.npz", **{k.replace(" ", "_"): v for k, v in scores.items()},
                        seg_id=metaB.seg_id.to_numpy())
    rows = []
    for name, sc_ in scores.items():
        cvm = float(sel[sel.family == name].capture.iloc[0]) if (sel.family == name).any() else np.nan
        for scope, m in [("Seven counties", candB), ("Detroit", candB & detB)]:
            for b in BUDGETS:
                rows.append(dict(model=name, scope=scope, setting="all candidates", budget=b, cv_mean=cvm,
                                 capture=capture(sc_[m], milesB[m], ykaB[m], b, rng, draws=50)))
            rows.append(dict(model=name, scope=scope, setting="within category 1", budget=0.10, cv_mean=cvm,
                             capture=capture(np.where(cat1[m], sc_[m], -np.inf), milesB[m], ykaB[m], 0.10, rng, draws=50)))
    test = pd.DataFrame(rows)
    test.to_csv(TAB / "18_rank_test.csv", index=False, float_format="%.5g")
    routes = pd.factorize(metaB.pr)[0]
    idx_c = np.flatnonzero(candB)
    groups = pd.Series(idx_c).groupby(routes[idx_c]).apply(np.array).to_list()
    boot = []
    for r in range(200):
        pk = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        base = {b: capture(scores["EB, all crashes"][pk], milesB[pk], ykaB[pk], b, rng) for b in BUDGETS}
        pk1 = pk                                     # within category 1 (10% of the resampled candidate miles)
        base1 = capture(np.where(cat1[pk1], scores["EB, all crashes"][pk1], -np.inf), milesB[pk1], ykaB[pk1], 0.10, rng)
        for name, sc_ in scores.items():
            for b in BUDGETS:
                boot.append(dict(rep=r, model=name, setting="all candidates", budget=b,
                                 diff_vs_eb=capture(sc_[pk], milesB[pk], ykaB[pk], b, rng) - base[b]))
            boot.append(dict(rep=r, model=name, setting="within category 1", budget=0.10,
                             diff_vs_eb=capture(np.where(cat1[pk1], sc_[pk1], -np.inf), milesB[pk1], ykaB[pk1], 0.10, rng)
                             - base1))
    pd.DataFrame(boot).to_csv(TAB / "18_rank_bootstrap.csv", index=False, float_format="%.5g")
    pd.set_option("display.width", 220)
    print(test.pivot_table(index="model", columns=["scope", "setting", "budget"], values="capture").round(3).to_string())
    log("done")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["cv", "test", "all"])
    ap.add_argument("--families", default="all")
    a = ap.parse_args()
    fams = ["EB, all crashes", *CONFIGS] if a.families == "all" else [f.strip() for f in a.families.split(";")]
    if a.stage in ("cv", "all"):
        stage_cv(fams)
    if a.stage in ("test", "all"):
        stage_test()


if __name__ == "__main__":
    main()

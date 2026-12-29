"""How well do road data predict the number of crashes on a segment in a later year?

Population: every inventory segment in Detroit, with the years that had no crash. Models are fitted on 2016-2021,
settings are chosen on 2022-2023, and 2024-2025 is scored once. All models predict crashes per mile and are scored by the
mean Poisson deviance of the counts, so a segment's length is an exposure and not a feature.

  constant       one rate for the whole city
  road class     one rate per functional class
  regression     Poisson regression on class, owner, ramp, divided road, lanes, traffic per lane, capacity category, pavement
  boosting       gradient-boosted trees with the same inputs
  own history    the segment's own average of earlier years, shrunk towards the regression (Empirical Bayes)
  history + road boosting that also sees the segment's own shrunken average

Further tests: routes that were never seen in training, the value of each road attribute on the same segments, and
transfer between Detroit and the rest of the region.

Outputs: outputs/tables/31_count_models.csv, 31_attribute_value.csv, 31_transfer.csv
"""
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from paths import TAB

TRAIN, TUNE, TEST = range(2016, 2022), range(2022, 2024), range(2024, 2026)
SEED = 17
CATEGORIES = ["nfc", "legalsystem", "ramp", "trafalign", "flag"]
NUMBERS = ["log_volume", "pav_lanes_seg", "pav_prev_seg"]
INPUTS = CATEGORIES + NUMBERS


def frame() -> pd.DataFrame:
    f = pd.read_pickle(TAB / "segment_year.pkl")
    f = f[f.miles.gt(0)].copy()
    f["log_volume"] = np.log(f.lane_vol.where(f.lane_vol.gt(0)))
    for c in CATEGORIES:
        f[c] = f[c].astype(object).where(f[c].notna(), "none").astype(str)
    return f.sort_values(["seg_id", "YEAR"], ignore_index=True)


def deviance(y, mu, weight=None) -> float:
    y, mu = np.asarray(y, float), np.maximum(np.asarray(mu, float), 1e-9)
    d = 2 * (np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0) - y + mu)
    return float(np.average(d, weights=weight))


def regression(alpha):
    prep = make_column_transformer((OneHotEncoder(handle_unknown="ignore"), CATEGORIES),
                                   (make_pipeline(Fill(), StandardScaler()), NUMBERS))
    return make_pipeline(prep, PoissonRegressor(alpha=alpha, max_iter=2000))


class Fill:
    """Missing numbers become the training mean, with a flag column for each."""

    def fit(self, X, y=None):
        self.mean_ = X.mean()
        return self

    def transform(self, X):
        return np.column_stack([X.fillna(self.mean_).to_numpy(float), X.isna().to_numpy(float)])

    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)

    def get_params(self, deep=True):
        return {}

    def set_params(self, **_):
        return self


def boosting(leaf, rate, categorical):
    return HistGradientBoostingRegressor(loss="poisson", learning_rate=rate, max_iter=250, max_leaf_nodes=leaf,
                                         min_samples_leaf=100, l2_regularization=5.0, categorical_features=categorical,
                                         early_stopping=False, random_state=SEED)


def fit(kind, setting, X, d):
    """A function that predicts counts. Rates are learned with miles as weights, which is a Poisson model with exposure."""
    rate = (d.crashes / d.miles).to_numpy()
    if kind == "constant":
        level = d.crashes.sum() / d.miles.sum()
        return lambda Z, m: np.full(len(Z), level) * m
    if kind == "road class":
        by = d.groupby("nfc").crashes.sum() / d.groupby("nfc").miles.sum()
        return lambda Z, m: Z["nfc"].astype(str).map(by).fillna(d.crashes.sum() / d.miles.sum()).to_numpy(float) * m
    if kind == "regression":
        model = regression(setting).fit(X, rate, poissonregressor__sample_weight=d.miles / d.miles.mean())
    else:
        model = boosting(*setting, [c for c in X if str(X[c].dtype) == "category"]).fit(X, rate, sample_weight=d.miles / d.miles.mean())
    return lambda Z, m: model.predict(Z) * m


GRID = {"constant": [None], "road class": [None], "regression": [0.001, 0.01, 0.1], "boosting": [(7, 0.1), (15, 0.1), (31, 0.1)]}


def matrix(d, columns=INPUTS):
    return d[columns].astype({c: "category" for c in columns if c in CATEGORIES})


def choose(kind, d, columns=INPUTS):
    """The setting with the lowest deviance on the tuning years."""
    X, tr, tu = matrix(d, columns), d.YEAR.isin(TRAIN), d.YEAR.isin(TUNE)
    if len(GRID[kind]) == 1:
        return GRID[kind][0]
    score = {s: deviance(d.crashes[tu], fit(kind, s, X[tr], d[tr])(X[tu], d.miles[tu].to_numpy())) for s in GRID[kind]}
    return min(score, key=score.get)


def shrink(d, base_rate, until):
    """Empirical Bayes: each road's own record, pulled toward what similar roads
    suggest. The more crashes are expected, the more the own record counts."""
    past = d[d.YEAR.le(until)]
    past = past.assign(expected=base_rate[d.YEAR.le(until)] * past.miles)
    g = past.groupby("seg_id").agg(n=("crashes", "sum"), mu=("expected", "sum"),
                                   years=("YEAR", "size"))
    excess = ((g.n - g.mu) ** 2 - g.mu).sum()          # method of moments
    alpha = max(excess / (g.mu ** 2).sum(), 1e-6)
    w = 1 / (1 + alpha * g.mu)
    average = (w * g.mu + (1 - w) * g.n) / g.years
    return average.reindex(d.seg_id).to_numpy()


def main():
    rng, everything = np.random.default_rng(SEED), frame()
    d = everything[everything.either_detroit.eq(1)].reset_index(drop=True)
    X, m, y = matrix(d), d.miles.to_numpy(), d.crashes.to_numpy()
    tr, te = d.YEAR.isin(TRAIN).to_numpy(), d.YEAR.isin(TEST).to_numpy()
    known = d.YEAR.le(max(TUNE)).to_numpy()                              # after tuning, refit on every year before the test
    setting = {k: choose(k, d) for k in GRID}
    print("settings", setting, flush=True)
    pred = {k: fit(k, setting[k], X[known], d[known])(X, m) for k in GRID}

    # own history uses the years before the test only; the boosted version learns from histories that end a year earlier
    early = fit("regression", setting["regression"], X[tr], d[tr])(X, np.ones(len(d)))
    pred["own history"] = shrink(d, pred["regression"] / m, max(TUNE))
    past = X.assign(history=np.where(te, pred["own history"], shrink(d, early, max(TRAIN))) / m)
    tune = d.YEAR.isin(TUNE).to_numpy()
    pred["history + road"] = fit("boosting", (7, 0.05), past[tune], d[tune])(past, m)

    print("fitted on 2016-2023", flush=True)
    fold = np.zeros(len(d), int)
    for k, (_, hold) in enumerate(GroupKFold(5).split(X, groups=d.pr)):
        fold[hold] = k
    unseen = {k: np.zeros(len(d)) for k in GRID}
    for f in range(5):
        a, b = known & (fold != f), te & (fold == f)
        for k in GRID:
            unseen[k][b] = fit(k, setting[k], X[a], d[a])(X[b], m[b])

    code, routes = pd.factorize(d.pr[te])
    draws = rng.multinomial(len(routes), np.full(len(routes), 1 / len(routes)), 500)
    rows = []
    for test, group in (("later years", pred), ("unseen routes, later years", unseen)):
        for k, p in group.items():
            boot = [deviance(y[te], p[te], w[code]) for w in draws]
            rows.append(dict(test=test, model=k, setting=str(setting.get(k, "")), rows=int(te.sum()), crashes=int(y[te].sum()), deviance=deviance(y[te], p[te]),
                             lo=np.percentile(boot, 2.5), hi=np.percentile(boot, 97.5), predicted=p[te].sum()))
    out = pd.DataFrame(rows)
    out.to_csv(TAB / "31_count_models.csv", index=False, float_format="%.6g")
    print(out.round(3).to_string())

    # value of each attribute: the same model on the same segments, with and without it
    base, rows = ["nfc", "ramp", "trafalign"], []
    for name, cols, has in (("owner", ["legalsystem"], d.legalsystem.ne("none")), ("capacity screen", ["flag", "log_volume"], d.log_volume.notna()),
                            ("pavement rating", ["pav_prev_seg"], d.pav_prev_seg.notna())):
        a, b = (known & has).to_numpy(), (te & has).to_numpy()
        with_, without = (fit("boosting", setting["boosting"], matrix(d[a], c), d[a])(matrix(d, c)[b], m[b]) for c in (base + cols, base))
        c2, r2 = pd.factorize(d.pr[b])
        w = rng.multinomial(len(r2), np.full(len(r2), 1 / len(r2)), 500)
        gain = [100 * (1 - deviance(y[b], with_, k[c2]) / deviance(y[b], without, k[c2])) for k in w]
        rows.append(dict(attribute=name, rows=int(b.sum()), without=deviance(y[b], without), with_it=deviance(y[b], with_),
                         reduction_pct=100 * (1 - deviance(y[b], with_) / deviance(y[b], without)), lo=np.percentile(gain, 2.5), hi=np.percentile(gain, 97.5)))
    pd.DataFrame(rows).to_csv(TAB / "31_attribute_value.csv", index=False, float_format="%.5g")
    print(pd.DataFrame(rows).round(3).to_string())

    rows = []
    rest = everything[everything.either_detroit.eq(0)].reset_index(drop=True)
    XR = rest[INPUTS].astype(X.dtypes.to_dict())                        # the same category levels in both places
    for name, src, SX, dst, DX in (("Detroit to the rest", d, X, rest, XR), ("the rest to Detroit", rest, XR, d, X), ("Detroit to Detroit", d, X, d, X)):
        a, b = src.YEAR.le(max(TUNE)), dst.YEAR.isin(TEST)
        p = fit("boosting", setting["boosting"], SX[a], src[a])(DX[b], dst.miles[b].to_numpy())
        rows.append(dict(transfer=name, observed=int(dst.crashes[b].sum()), predicted=p.sum(), error_pct=100 * (p.sum() / dst.crashes[b].sum() - 1),
                         deviance=deviance(dst.crashes[b], p)))
    pd.DataFrame(rows).to_csv(TAB / "31_transfer.csv", index=False, float_format="%.5g")
    print(pd.DataFrame(rows).round(3).to_string())


if __name__ == "__main__":
    main()

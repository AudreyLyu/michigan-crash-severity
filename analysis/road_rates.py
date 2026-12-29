"""How often crashes happen on Detroit's roads, and how severe they are, by road class, owner, spare capacity and pavement.

Plain rates, no model: crashes per mile and year, and the K/A share of the crashes. Intervals come from resampling
whole routes, because the segments of one route are not independent.

Outputs: outputs/tables/30_coverage.csv, 30_owner_rates.csv, 30_capacity_rates.csv, 30_pavement_severity.csv
"""
import numpy as np
import pandas as pd

from paths import TAB

DRAWS, SEED = 1000, 31
CLASS = {3: "principal arterial", 4: "minor arterial", 5: "major collector"}
OWNER = {1: "state trunkline", 2: "county primary", 3: "county local", 4: "city major", 5: "city minor"}
CAPACITY = {**{float(k): f"category {k}" for k in range(1, 6)}, 0.0: "not a candidate"}


def intervals(routes: pd.Series, top: np.ndarray, bottom: np.ndarray, rng) -> tuple[float, float]:
    """95% interval of sum(top) / sum(bottom) over resampled routes."""
    code, _ = pd.factorize(routes)
    n = code.max() + 1
    a, b = np.bincount(code, top, n), np.bincount(code, bottom, n)
    w = rng.multinomial(n, np.full(n, 1 / n), DRAWS)
    with np.errstate(invalid="ignore", divide="ignore"):
        return tuple(np.nanpercentile(w @ a / (w @ b), [2.5, 97.5]))


def rates(d: pd.DataFrame, by: list[str], rng) -> pd.DataFrame:
    rows = []
    for key, g in d.groupby(by, observed=True):
        lo, hi = intervals(g.pr, g.crashes.to_numpy(float), g.miles.to_numpy(float) * 10, rng)
        klo, khi = intervals(g.pr, 100.0 * g.ka.to_numpy(), g.crashes.to_numpy(float), rng)
        rows.append(dict(zip(by, key)) | dict(segments=len(g), miles=g.miles.sum(), crashes=int(g.crashes.sum()), ka=int(g.ka.sum()),
                         per_mile_year=g.crashes.sum() / g.miles.sum() / 10, lo=lo, hi=hi,
                         ka_share=100 * g.ka.sum() / g.crashes.sum(), ka_lo=klo, ka_hi=khi))
    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(SEED)
    c, f = pd.read_pickle(TAB / "crash_level.pkl"), pd.read_pickle(TAB / "segment_year.pkl")
    seg = f.groupby("seg_id").agg(crashes=("crashes", "sum"), ka=("ka", "sum")).join(
        f.drop_duplicates("seg_id").set_index("seg_id")[["pr", "miles", "nfc", "legalsystem", "ramp", "flag", "capacity_candidates", "either_detroit", "road_name"]])

    # which share of the crashes has each road attribute
    has = pd.DataFrame({"road segment": c.seg_id.notna(), "pavement rating": c.pav_prev.notna(), "capacity screen": c.capacity_candidates.eq(1)})
    has["all three"] = has.all(axis=1)
    pd.concat([(100 * has[m].mean()).rename(s) for s, m in (("Detroit", c.detroit.eq(1)), ("Seven counties", c.detroit.ge(0)))],
              axis=1).rename_axis("attribute").to_csv(TAB / "30_coverage.csv", float_format="%.4f")

    city = seg[seg.either_detroit.eq(1)]
    whole = city.assign(owner=city.legalsystem.map(OWNER).fillna("other"))
    share = whole.groupby("owner")[["miles", "crashes", "ka"]].sum()
    share[["miles_pct", "crashes_pct", "ka_pct"]] = 100 * share / share.sum()
    share.to_csv(TAB / "30_owner_totals.csv", float_format="%.4f")

    street = seg[seg.ramp.ne(1)]
    d = street[street.either_detroit.eq(1) & street.nfc.isin(CLASS)]
    own = rates(d.assign(road_class=d.nfc.map(CLASS), owner=d.legalsystem.map(OWNER).fillna("other")), ["road_class", "owner"], rng)
    own.to_csv(TAB / "30_owner_rates.csv", index=False, float_format="%.5g")

    cap = []
    for scope, g in (("Detroit", street[street.either_detroit.eq(1)]), ("Seven counties", street)):
        g = g[g.nfc.eq(3) & g.capacity_candidates.eq(1) & g.flag.isin(CAPACITY)]
        cap.append(rates(g.assign(capacity=g.flag.map(CAPACITY)), ["capacity"], rng).assign(scope=scope))
    pd.concat(cap).to_csv(TAB / "30_capacity_rates.csv", index=False, float_format="%.5g")

    # severity of crashes by the pavement rating of the previous year, days resampled
    pav = []
    for scope, g in (("Detroit", c[c.detroit.eq(1)]), ("Seven counties", c)):
        band = pd.cut(g.pav_prev, [0, 4, 7, 10], labels=["1-4", "5-7", "8-10"])
        for b, x in g.groupby(band, observed=True):
            lo, hi = intervals(x.day_id, 100.0 * x.ka.to_numpy(), np.ones(len(x)), rng)
            pav.append(dict(scope=scope, rating=b, crashes=len(x), ka=int(x.ka.sum()), ka_share=100 * x.ka.mean(), lo=lo, hi=hi))
    pd.DataFrame(pav).to_csv(TAB / "30_pavement_severity.csv", index=False, float_format="%.5g")
    print(share.round(1).to_string(), own.round(2).to_string(), pd.concat(cap).round(2).to_string(), pd.DataFrame(pav).round(2).to_string(), sep="\n\n")


if __name__ == "__main__":
    main()
